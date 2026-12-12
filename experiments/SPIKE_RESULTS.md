# KV-branching spike: results (2026-12-12)

**Question:** can one long context be forked into 8 agent branches on a 24 GB MacBook using about the memory of one context, without changing the output?

**Answer:** yes for memory. Output stays within the normal rounding noise of batched decoding. A fused Metal kernel didn't beat plain MLX at this shape (see "Kernel work"), and the reason is now measured.

## Setup
- MacBook Pro M4 Pro, 16-core GPU, 24 GB. MLX 0.32.5, mlx-lm 0.32.2.
- Model: `mlx-community/Qwen3-8B-4bit` (weights 4.29 GB in memory, KV 144 KiB per token).
- Context: the mlx-lm source tree, cut to 8,192 or 32,768 tokens. Each branch adds its own suffix (`# Review idea #i:`) and greedy-decodes 64 tokens.
- Three paths:
  - **single:** one branch on the stock cache.
  - **naive:** 8 full copies of the context's KV, batched.
  - **shared:** the context's KV stored once, plus a private tail per branch. Attention reads the shared part once for all 8 branches and merges it with each tail using log-sum-exp (cascade attention).
- Code: `spike.py`, `test_cascade.py`. Raw numbers: `results/*.json`.

## Results (measured)

| Context | Path | Peak memory | Fork time | Decode, all 8 branches |
|---|---|---|---|---|
| 8K | single (1 branch) | 6.9 GB | – | 40.4 tok/s (1 branch) |
| 8K | naive copies | **15.1 GB** | copy is deferred to the first write | 98–114 tok/s |
| 8K | shared prefix | **6.9 GB** | 0.05–2 ms | 117–119 tok/s |
| 32K | single (1 branch) | 13.7 GB* | – | 11.7 tok/s (1 branch) |
| 32K | naive copies | ~40 GB estimated, **does not fit** | – | – |
| 32K | shared prefix | **10.3 GB** | 0.5 ms | 27.3 tok/s (2.3× single) |

\*This includes a second copy of the context's KV that the reference check keeps alive.

At 32K, eight branches on a shared prefix take 10.3 GB peak. Naive copies would need about 40 GB, which can't run on this machine. Prefill is paid once: 32K tokens took 276 s (118 tok/s).

## Correctness
- **Random tensors, float32:** cascade attention matches standard attention with **zero** error (`test_cascade.py`). The math is exact.
- **Real model, bfloat16:** the first-step logits differ from an unforked run by at most 0.13–0.25.
  - Greedy tokens agree for 6–64 of 64 tokens, depending on the branch.
  - The **stock kernel shows the same drift**: plain batched copies (naive path) differ by 0.13–0.19 and diverge on the same branch at the same token (branch 2, token 15).
  - So the divergence is ordinary bf16 rounding from batching, not a fork bug.
  - Running cascade attention in float32 (`--precise`) doesn't remove it, because the rest of the model is bf16.
- **Bit-exact output** would need batch-invariant kernels. That's a possible v1 headline feature, not done here.

## Kernel work (round 2, same day)

**Goal:** speed up the shared-prefix attention with a hand-written Metal kernel (`cascade_kernel.py`).

**Interleaved profile (`profile_step.py`, 32K, 8 branches, medians of 3 rounds):**

| Attention mode | ms per decode step | Total tok/s |
|---|---|---|
| fused kernel v4 | 183.6 | 43.6 |
| plain MLX ops | 185.0 | 43.2 |
| prefix attention switched off | 24.2 | 330 |

- Attention over the shared prefix takes about **160 of 184 ms** per step. Everything else, including the 4.3 GB of weights, takes about 24 ms.
- This run's single-branch baseline was 24.7 tok/s, against 11.7 in the morning run. Run-to-run variance on this laptop is about 2×, so compare only interleaved runs.

**Kernel versions.** Each matches reference attention to about 1e-7 (`test_kernel.py`). Times are per layer at 32K with realistic inputs: 36 distinct prefixes, so nothing stays warm in cache.

| Version | Idea | ms/layer |
|---|---|---|
| plain MLX ops | `q @ K^T`, softmax, `@ V` | **3.55** |
| v1 | one simdgroup per query row, `simd_sum` per key | ~4.5 |
| v2 | 8×8 matrix units, float tiles staged in threadgroup memory | ~8.2 |
| v3 | matrix units, loads straight from device memory | ~5.8 |
| v4 | coalesced 16-byte tile loads, bf16 tiles, 4 independent score chains | 3.9 (3.1 with a warm cache) |
| MLX `fast.sdpa`, branches folded into query rows | MLX's own matrix-unit prefill kernel | 3.9 (only 8 threadgroups, no split across keys) |
| MLX `fast.sdpa`, 8 full copies | stock decode kernel | 10.8 (and needs 8× the memory) |

**Why the kernel can't win yet (measured):**
- With 8 branches, each KV head serves 32 query rows. One layer is 4.3 GFLOP, so at 32K the attention is limited by **compute, not memory**: about 0.7 ms at this GPU's measured 6.0 TFLOPS peak (MLX bf16 GEMM, 4096²).
- Thin shapes don't reach that peak. MLX's own GEMMs for exactly these shapes take 0.99 ms (QK) + 2.28 ms (PV) = **3.27 ms**, before any softmax.
- So the plain-MLX path is already at MLX's GEMM speed for this shape (about 1.2 TFLOPS effective). v4 roughly ties it.
- v4's weakness: every K/V fragment it loads from threadgroup memory feeds only one 8×8 multiply-accumulate. Fast GEMM kernels reuse each loaded fragment across several output tiles (register blocking).

**How to get the next 2×:**
1. Register-block v4 so each loaded K/V fragment feeds 2–4 MMAs. For example, one simdgroup owns 16–32 rows, with the head dim split across simdgroups and a small reduction.
2. Separately, overlap the shared-prefix attention with the weight matmuls, which are memory-bound and idle the ALUs.

Expect days of tuning for (1). The headroom is about 3.5 ms → under 1.5 ms per layer, which would take 32K / 8 branches from about 44 to about 100 tok/s total.

## What this means for v1
1. **The memory claim holds.** 8 branches at 32K fit in about 10 GB instead of about 40 GB. That's the demo.
2. **Speed is limited by compute, not memory.** My first estimate assumed memory-bandwidth limits, and that was wrong for 8+ branches (see "Kernel work"). Measured: 43 tok/s total at 32K, against 24.7 tok/s for one branch alone, in an interleaved run. The kernel road to about 100 tok/s is register blocking.
3. **Still to build for v1:** a real API (`fork / snapshot / rollback / free`), branches with uneven tail lengths, branches forking again (nested prefixes), and hybrid models whose recurrent state can't be trimmed (Qwen3.5+).

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -e .
./scripts/fetch_model.sh mlx-community/Qwen3-8B-4bit
.venv/bin/python experiments/test_cascade.py
.venv/bin/python experiments/spike.py --model models/Qwen3-8B-4bit --ctx 8192 --branches 8
.venv/bin/python experiments/spike.py --model models/Qwen3-8B-4bit --ctx 32768 --branches 8
```

## Kernel work (round 3, v0.2): slicing beats a custom kernel, for now

The single (32 rows x 32K) @ (32K x 128) matmul pair leaves most of the GPU idle. Attending the shared segment in 2,048-key slices (views of the segment, no copy, any length) and merging the slices' partial results by log-sum-exp keeps it busy. Wrapping that in `mx.compile` also fuses the softmax passes over the score matrix.

Per layer at 32K, 8 branches, cold cache (`bench_split.py`, segments are views into padded buffers as `Tail.freeze` makes them):

| Variant | ms per layer |
|---|---|
| v0.1: one matmul pair | 4.0 (4.6 at an uneven 32,771 keys) |
| v0.1, compiled | 3.5 |
| 2,048-key slices, compiled | **2.5** (2.4 at 32,771 keys) |
| Equal chunks via `reshape` (only when the length divides) | 2.3 |

End to end on Qwen3-8B 4-bit with 8 branches, A/B in one process (`ab_attention.py`): **37.9 → 57.0 tok/s total at 32K, 88.9 → 105.8 at 8K**. With the shared context quantized to 8 bits (`bench_quant.py`): 73 tok/s at 32K, 8.4 GB peak.

Two traps on the way:
- `reshape` on a segment view (a slice of the tail's padded buffer) would copy the whole segment every step. Slicing along the key axis keeps views.
- `mx.as_strided` on such a view returns wrong values, because the input is made contiguous first.

Issue #4's target of about 1.5 ms per layer is still open. That last stretch needs a hand-written kernel.
