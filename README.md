<div align="center">

# kvbranch

**`git branch` for your local LLM's memory.**<br>
Fork, snapshot and roll back a model's KV cache on Apple silicon. 8 agent branches share one long context, stored once.

[![PyPI](https://img.shields.io/pypi/v/kvbranch.svg)](https://pypi.org/project/kvbranch/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Platform: Apple silicon](https://img.shields.io/badge/platform-Apple%20silicon-lightgrey.svg)](#install)
[![Built on MLX](https://img.shields.io/badge/built%20on-MLX-orange.svg)](https://github.com/ml-explore/mlx)
[![Tests](https://github.com/Akshaysanthosh/kvbranch/actions/workflows/tests.yml/badge.svg)](https://github.com/Akshaysanthosh/kvbranch/actions/workflows/tests.yml)

[Website](https://akshaysanthosh.github.io/kvbranch/) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Roadmap](#roadmap) · [Contributing](CONTRIBUTING.md)

<img src="assets/memory.svg" alt="Peak memory for 8 branches of Qwen3-8B: 10.3 GB with kvbranch at 32K context, versus about 40 GB when the context is copied per branch" width="720">

</div>

## Why

Agents don't think in one straight line. They try several plans, run tree search or best-of-N, and back up when a tool call goes wrong. Every one of those paths starts from the same long context: the codebase, the documents, the conversation so far.

On a laptop, copying that context once per path is what runs you out of memory. Qwen3-8B needs 4.5 GB of KV cache for 32K tokens, so 8 copies need 36 GB, more than a 24 GB MacBook has. kvbranch stores the shared part **once** and gives each branch only its own new tokens.

- **Fork in milliseconds.** `fork()` and `snapshot()` copy nothing: 5–8 ms for 36 layers at 32K context.
- **Roll back for free.** Return any branch to any snapshot, its own or another branch's.
- **Decode branches together.** Branches at different lengths decode in one batch, and the shared context is read once per step for all of them.
- **Exact.** Forked branches match plain mlx-lm token for token in float32 tests.
- **Built for agents.** Beam search, multiple-choice scoring, snapshots on disk, and an OpenAI-compatible server whose `n` completions fork from one prefill.
- **Small.** About 1,000 lines of Python on top of [mlx-lm](https://github.com/ml-explore/mlx-lm). No changes to model code.

## Install

```bash
pip install kvbranch
```

You need a Mac with Apple silicon and Python 3.10+. To work on the code instead:

```bash
git clone https://github.com/Akshaysanthosh/kvbranch && cd kvbranch
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Quick start

```python
from mlx_lm import load
from kvbranch import Session

model, tok = load("mlx-community/Qwen3-8B-4bit")
session = Session(model, tok)

root = session.new_branch()
root.feed(tok.encode(long_document))          # pay for the long context once

plans = root.fork(8)                          # 8 branches, nothing copied
for branch, question in zip(plans, questions):
    branch.feed(tok.encode(question))         # each branch gets its own prompt

snaps = [b.snapshot() for b in plans]         # save points, nothing copied
answers = session.generate(plans, max_tokens=256)   # all 8 decode together

plans[3].rollback(snaps[3])                   # undo branch 3
deeper = plans[5].fork(2)                     # branches can fork again
print(session.memory(plans))                  # shared bytes counted once
```

More from the same session:

```python
from kvbranch import beam_search, score

scores = score(session, root, [tok.encode(o) for o in options])   # rank answers, prompt fed once
beams = beam_search(session, root, width=4, max_tokens=64)        # beams share their history

session.save(root.snapshot(), "codebase.safetensors")             # prefill once, reuse tomorrow
snap = session.load("codebase.safetensors")
small = session.compact(snap, bits=8)                             # 8-bit shared context: ~half the memory
worker = session.new_branch(small)
```

Or run it as a server any OpenAI client can talk to:

```bash
python -m kvbranch.server --model mlx-community/Qwen3-8B-4bit --port 8080
```

`n` > 1 prefills the prompt once and decodes the completions as forks of it. Prompts and finished conversations are kept as snapshots, so the next turn of a chat, or the next agent with the same system prompt, prefills only what is new. A 2.8K-token prompt that takes 8.8 s the first time answers in 0.9 s the second.

Runnable versions:

| Example | What it shows |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | One story, three endings in different styles, a rollback. Uses Qwen3-0.6B by default (~0.4 GB download). |
| [`examples/code_review.py`](examples/code_review.py) | 32K tokens of the mlx-lm source in context, 8 reviewer branches each answering a different question. |
| [`examples/search.py`](examples/search.py) | Multiple-choice scoring and beam search from one shared prompt. |

Sample output from `code_review.py` on Qwen3-8B, where each answer comes from its own branch of one shared context:

> **Which function above is the riskiest to change, and why?** The `generate` function. It directly controls the core generation logic, and changes could break compatibility with existing models, tokenizers, or use cases.

> **Suggest one concrete speedup for token generation in this code.** Use speculative decoding (draft models) to predict a few tokens ahead and validate them, reducing the number of full model evaluations needed.

## API

| Call | What it does | Cost |
|---|---|---|
| `Session(model, tokenizer)` | Wrap a loaded mlx-lm model | – |
| `session.new_branch(snapshot=None)` | An empty branch, or one starting from a snapshot | – |
| `branch.feed(tokens)` | Append tokens (prefill); sets `branch.logits` | normal prefill |
| `branch.fork(n)` | `n` children that share everything `branch` has seen | O(layers), no copy |
| `branch.snapshot()` | A save point | O(layers), no copy |
| `branch.rollback(snap)` | Return to any snapshot | O(1) |
| `branch.free()` | Drop the branch; shared history lives on while others use it | – |
| `session.generate(branches, max_tokens, sampler=None)` | Decode all branches together until EOS or `max_tokens` | one batched step per token |
| `make_sampler(temperature=0.0, top_p=1.0)` | Create a batched sampler with optional nucleus (top-p) sampling. Non-positive temperature uses greedy decoding; `top_p=1.0` disables nucleus filtering. Import from `kvbranch`. | per decoding step |
| `session.step(branches, tokens)` | Append one given token to each branch | one batched step |
| `score(session, branch, continuations)` | Log-probability of each continuation after `branch` | batched, no copy |
| `beam_search(session, branch, width, max_tokens)` | Beam search; beams fork only where they split | one batched step per token |
| `session.save(snap, path)` / `session.load(path)` | Snapshot to and from a safetensors file; load checks the model | one write / read |
| `branch.compact(keep=None, bits=None)` | Merge the branch's own segments into one, keeping `keep` shared | one copy of those segments |
| `session.compact(snap, bits=8)` | The same state in one segment, optionally 8- or 4-bit | one copy |
| `session.memory(branches)` | Bytes held, shared parts counted once, vs. copying | – |

## How it works

```mermaid
graph LR
    P["shared segment<br/>32K-token context<br/>(stored once)"] --> A["branch A<br/>private tail"]
    P --> B["branch B<br/>private tail"]
    P --> S["segment<br/>B's snapshot"]
    S --> B1["branch B1<br/>private tail"]
    S --> B2["branch B2<br/>private tail"]
```

1. **Segments and tails.** A branch is a path of immutable *segments*, shared and never copied, plus one private *tail* that grows as it generates. `fork()` and `snapshot()` freeze the tail into a new segment and point the children at it. `rollback()` swaps the path back.
2. **Cascade attention.** At each decode step, every unique segment is attended **once** for all the branches that contain it. Branches and the query heads that share a KV head are folded into one matrix multiply. Each branch's partial results are merged with log-sum-exp, which is exact, not an approximation.
3. **Per-branch positions.** RoPE takes a different position for each row, so branches of different lengths decode in the same batch.
4. **mlx-lm stays unchanged.** kvbranch hands the model a per-layer cache object and routes its attention call. Model files are untouched.

The design draws on shared-prefix attention work for GPU servers: [Hydragen](https://arxiv.org/abs/2402.05099), [FlashInfer's cascade inference](https://flashinfer.ai/2024/02/02/cascade-inference.html) and [SGLang's RadixAttention](https://arxiv.org/abs/2312.07104). kvbranch brings the idea to a laptop, with an API built for agents that branch and back up.

## Benchmarks

MacBook Pro M4 Pro (16-core GPU, 24 GB), Qwen3-8B 4-bit, 8 branches:

| | 8K context | 32K context |
|---|---|---|
| Peak memory, **kvbranch** | **6.4 GB** | **10.3 GB** |
| Peak memory, context copied per branch | 15.1 GB | ~40 GB (doesn't fit) |
| Fork | < 1 ms | 5–8 ms |
| Decode, all 8 branches together | **106 tok/s** | **57–60 tok/s** |
| Decode, all 8, shared context in 8-bit | – | 73 tok/s, 8.4 GB peak |
| Decode, 1 branch, stock mlx-lm | ~40 tok/s | 12–25 tok/s |

- At 32K, the 8 branches together decode several times faster than one branch alone.
- v0.2 attends long shared segments in 2K-key slices under `mx.compile`: 38 → 57 tok/s at 32K and 89 → 106 tok/s at 8K, measured A/B in one process.
- The code-review demo reports about 42 tok/s at 32K (27.6 in v0.1): its branches stop at different times and leave the batch, so later steps decode fewer rows.
- The 8-bit context's output is close to float16's but not identical (all 64 tokens matched in 4 of 8 branches).
- Speed on this laptop varies between runs, so comparisons come from interleaved runs.

Reproduce:

```bash
python examples/code_review.py --ctx 32768                                    # API, real model
python experiments/ab_attention.py --ctx 32768                                # v0.1 vs v0.2 attention
python experiments/bench_quant.py --ctx 32768                                 # float16 vs 8-bit vs 4-bit context
python experiments/spike.py --model mlx-community/Qwen3-8B-4bit --ctx 8192    # shared vs. copied
```

Full numbers, the Metal kernel experiments and why 32K decode is compute-bound rather than memory-bound: [experiments/SPIKE_RESULTS.md](experiments/SPIKE_RESULTS.md).

## Correctness

- 26 tests run on random-weight float32 models, no download needed. Forked, nested-forked, rolled-back, saved-and-loaded and uneven-length batched branches must match plain mlx-lm on the same token sequence: **identical tokens, logits within 2e-4**. The same checks run on every hybrid architecture ([`tests/test_models.py`](tests/test_models.py)), and beam search and scoring are compared with plain mlx-lm using a copied cache per candidate.
- Deliberately broken versions of the code (dropping a segment, giving every branch the same position, an off-by-one in the tail) fail the tests.
- In bf16, branches drift from an unforked run about as much as plain mlx-lm batching does, because batch size changes rounding. Rolling all 8 branches back and regenerating them as the same batch reproduces **8/8 answers token for token**.

## Supported models

- **Standard attention:** `qwen3`, `qwen3_moe`, `qwen2`, `llama`, `mistral`, `phi3`, `granite`, `olmo2`.
- **Hybrid, with recurrent layers:** `qwen3_5`, `qwen3_5_moe`, `qwen3_next` (Gated DeltaNet), `lfm2` (short convolutions), `nemotron_h`, `granitemoehybrid` (Mamba2). Each branch keeps its own fixed-size recurrent state; forks share it until they diverge, and snapshots include it.

Sliding-window caches (Gemma 3) raise `NotImplementedError` rather than give wrong answers. Hybrid support is tested on small random models of each architecture; reports from real checkpoints are welcome.

## Roadmap

- [x] Fork, snapshot, rollback and free, with batched decode
- [x] Nested forks and uneven branch lengths
- [x] Fused Metal prefix-attention kernels v1–v4 ([experiments](experiments/))
- [x] Sliced, compiled shared attention: 1.5× faster decode at 32K
- [x] Recurrent-state snapshots for hybrid models (Qwen3.5, Qwen3-Next, LFM2, Nemotron-H, Granite-4)
- [x] Segment compaction and quantized (8- and 4-bit) shared segments
- [x] Save and load snapshots to disk
- [x] Beam search, multiple-choice scoring and an OpenAI-compatible server with a prefix cache
- [ ] **Hand-written Metal kernel** for the last step to ~1.5 ms per layer at 32K (now ~2.5 ms, from 4.0; #4)
- [ ] Sliding-window layers (Gemma 3)
- [ ] Server: batching across concurrent requests
- [ ] Adapters for agent frameworks and structured generation (outlines, exo)
- [ ] Batch-invariant kernels for bit-exact bf16 branches

Want one of these? Open an issue to claim it. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Project layout

```
kvbranch/        the library: core.py (segments, branches, cascade attention),
                 search.py (score, beam search), server.py (OpenAI-compatible server)
tests/           equivalence tests against plain mlx-lm (no download needed)
examples/        quickstart and the 32K code-review demo
experiments/     the original spike, Metal kernels v1–v4, benchmarks, results
scripts/         chart generator and a resumable model downloader
```

## Citation

```bibtex
@software{kvbranch2026,
  title  = {kvbranch: branchable KV cache for local LLM agents on Apple silicon},
  author = {Akshaysanthosh},
  year   = {2026},
  url    = {https://github.com/Akshaysanthosh/kvbranch}
}
```

## Acknowledgements

Built on [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) from Apple's machine learning research team. The shared-prefix attention ideas come from Hydragen, FlashInfer and SGLang, credited above.

## License

[MIT](LICENSE)
