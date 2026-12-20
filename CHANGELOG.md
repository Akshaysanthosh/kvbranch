# Changelog

## 0.2.1 (2026-12-20)

**Fixed**
- Server: a request now reuses the longest prefix it shares with any earlier one. Before, the cache only helped when a new prompt extended a whole earlier prompt, so agents that shared a system prompt but asked different things prefilled it again each time. Qwen3-8B, 2.8K-token system prompt: the second agent's answer takes 0.8 s instead of 8.7 s.
- Hybrid models, whose recurrent state can't be cut, get extra snapshots after the system prompt and before the assistant header.
- The cache budget counts the full buffer behind a split segment, and releases buffers that are mostly unused.

## 0.2.0 (2026-12-12)

First release on PyPI.

**New**
- `score()`: log-probability of many continuations after one shared prompt, batched, no cache copies (multiple-choice evaluation, best-of-N ranking).
- `beam_search()`: beams fork only when two or more children survive a step.
- `Session.step()`: append one token to each of several branches in one batched pass.
- `Session.save()` / `Session.load()`: snapshots on disk (safetensors), so a long context is prefilled once across processes. Loading checks the model.
- `Branch.compact()` and `Session.compact()`: merge many small segments into one; optionally quantize a snapshot to 8 or 4 bits.
- OpenAI-compatible server (`python -m kvbranch.server`, or `kvbranch-server`): `n` completions fork from one prefill; prompts and conversations are cached as snapshots and reused by later requests.
- Models: Qwen3 MoE, and hybrid models with recurrent layers: Qwen3.5 (dense and MoE), Qwen3-Next, LFM2, Nemotron-H and Granite-4 hybrid (#5).

**Faster**
- Long shared segments are attended in 2K-key slices under `mx.compile` (#4). Qwen3-8B, 8 branches: 32K context 38 → 57 tok/s total, 8K 89 → 106 tok/s.
- 8-bit shared context at 32K: 73 tok/s total and 8.4 GB peak (float16: 60 tok/s, 10.4 GB).

**Fixed**
- Sessions size their per-layer state from the model's cache list (models with cache-less layers).

## 0.1.0

Fork, snapshot and rollback of a branchable KV cache with cascade attention; standard-attention models (Llama, Qwen2/3, Mistral, Phi-3, Granite, OLMo 2).
