# kvbranch

**Fork, snapshot and roll back a local LLM's memory on a Mac.** Load a long context once, then let 8 agent branches explore from it while the shared part is stored and read only once.

On a 24 GB MacBook Pro (M4 Pro) with Qwen3-8B 4-bit, 8 branches sharing a 32K-token context use **10.3 GB peak**. Copying the context per branch would need about 40 GB, which can't run on this machine.

```python
from mlx_lm import load
from kvbranch import Session

model, tok = load("mlx-community/Qwen3-8B-4bit")
s = Session(model, tok)

root = s.new_branch()
root.feed(tok.encode(repo_text))          # pay for the long context once

fixes = root.fork(8)                      # O(layers), nothing copied
for b, idea in zip(fixes, ideas):
    b.feed(tok.encode(idea))              # each branch gets its own prompt (any length)

snaps = [b.snapshot() for b in fixes]     # O(layers), nothing copied
outs = s.generate(fixes, max_tokens=256)  # all branches decode together

fixes[3].rollback(snaps[3])               # undo branch 3 back to its snapshot
best = fixes[5].fork(2)                   # branches can fork again
fixes[0].free()
print(s.memory(fixes))                    # shared bytes counted once vs. naive copies
```

## How it works
- **Segments and tails.** A branch's state is a path of immutable *segments*, shared and never copied, plus one private, growable *tail*.
  - `fork()` and `snapshot()` freeze the tail into a new segment, so they cost O(layers) and allocate nothing.
  - `rollback()` swaps the path back.
- **Cascade attention.** During batched decode, every unique segment is attended once for all the branches that contain it. Query heads that share a KV head, and all branches, are folded into one matrix. The partial results are merged per branch with log-sum-exp, which is exact.
- **Different positions per branch.** Each branch can sit at its own position (RoPE takes per-row offsets), so branches of different lengths decode in one batch.
- **Feeding many tokens** into one branch (prefill) uses MLX's fused attention over that branch's full key set.

## Measured (M4 Pro 16-core GPU, 24 GB, Qwen3-8B 4-bit, 2026-12-12)

| | 8K context | 32K context |
|---|---|---|
| Peak memory, 8 branches, shared | 6.4–6.9 GB | 10.3 GB |
| Peak memory, 8 branches, copied | 15.1 GB | ~40 GB (doesn't fit) |
| Fork | < 1 ms (spike) | 5–8 ms (API, 36 layers) |
| Decode, 8 branches, total | ~107–118 tok/s | ~28–44 tok/s (lower when branches finish early and leave the batch) |
| Decode, 1 branch, stock mlx-lm | ~40 tok/s | ~12–25 tok/s (varies run to run) |

Details, kernel experiments and why 32K decode is compute-bound: [SPIKE_RESULTS.md](SPIKE_RESULTS.md).

## Correctness
- `tests/test_api.py` checks 8 cases on a float32 random-weight Qwen3. In each, forked, nested-forked, rolled-back and uneven-length batched branches must produce **the same tokens and logits (within 2e-4)** as plain mlx-lm on the same token sequence.
- Deliberately broken versions of the code (dropping a segment, using one shared position) fail the tests.
- On the bf16 model, branches drift from unforked runs about as much as plain mlx-lm batching does (see SPIKE_RESULTS.md). It isn't bit-exact.
- Rollback is exact: in `demo.py`, rolling all 8 branches back and regenerating them as the same batch reproduces 8/8 answers token for token. Regenerating one branch *alone* can differ, because batch size changes bf16 rounding.

```bash
.venv/bin/python -m tests.test_api
.venv/bin/python test_kernel.py      # fused Metal kernels vs reference attention
.venv/bin/python demo.py --ctx 32768 # real model (fetch_model.sh mlx-community/Qwen3-8B-4bit first)
```

## Limits (v0.1)
- **Models:** standard-attention mlx-lm models only (`qwen3`, `qwen2`, `llama`, `mistral`, `phi3`, `granite`, `olmo2`). Hybrid and recurrent models (Qwen3.5+ Gated DeltaNet, Mamba) and sliding-window caches raise `NotImplementedError`. They need recurrent-state snapshots per segment, which is the next big item.
- **Speed at long context:** attention to the shared prefix is compute-bound with 8+ branches, at about 1.2 TFLOPS effective at this shape. Register-blocked Metal kernels are the planned fix (`cascade_kernel.py` holds v1–v4).
- **Segment growth:** every fork or snapshot adds a segment, and each decode step loops over all of them. There's no compaction yet.
- **KV precision:** the cache is not quantized.

## Demo
`demo.py` puts 32K tokens of the mlx-lm source into one chat turn, forks 8 branches, and gives each its own review question (chat template applied, thinking off). Sample answers from one run:

> **Which function above is the riskiest to change, and why?** The `generate` function. It directly controls the core generation logic, and changes could break compatibility with existing models, tokenizers, or use cases.

> **Suggest one concrete speedup for token generation in this code.** Use speculative decoding (draft models) to predict a few tokens ahead and validate them, reducing the number of full model evaluations needed.

## License
MIT. See [LICENSE](LICENSE).
