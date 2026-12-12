"""Search helpers built on branches: scoring candidate continuations and beam search.

Both feed the shared prompt once and never copy its KV cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import mlx.core as mx

from .core import Branch, Session


def _logprobs(logits: mx.array) -> mx.array:
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def score(
    session: Session,
    prefix: Branch,
    continuations: Sequence[Sequence[int]],
    batch_size: int = 16,
) -> List[float]:
    """Total log-probability of each continuation given everything `prefix` has seen.

    Use it for multiple-choice evaluation or to rank best-of-N candidates. The prefix is
    stored and attended once; continuations are scored in batches of `batch_size`.
    `prefix` must have been fed and is left unchanged.
    """
    if prefix.logits is None:
        raise ValueError("feed() the prefix branch first")
    first = _logprobs(prefix.logits)
    scores: List[float] = []
    for start in range(0, len(continuations), batch_size):
        group = [list(c) for c in continuations[start : start + batch_size]]
        if any(len(c) == 0 for c in group):
            raise ValueError("continuations must be non-empty")
        L = max(len(c) for c in group)
        kids = prefix.fork(len(group))
        try:
            total = [first[c[0]] for c in group]
            if L > 1:
                pad = [c + [c[-1]] * (L - len(c)) for c in group]  # right padding never affects earlier positions
                lp = _logprobs(session._forward(kids, mx.array(pad)))  # (B, L, vocab)
                for i, c in enumerate(group):
                    if len(c) > 1:
                        idx = mx.array(c[1:])
                        total[i] = total[i] + mx.take_along_axis(lp[i, : len(c) - 1], idx[:, None], axis=-1).sum()
            scores.extend(float(t.item()) for t in total)
        finally:
            for k in kids:
                k.free()
    return scores


@dataclass
class Beam:
    tokens: List[int]
    logprob: float
    branch: Optional[Branch]
    done: bool = False


def beam_search(
    session: Session,
    prefix: Branch,
    width: int = 4,
    max_tokens: int = 64,
    stop_tokens: Optional[set] = None,
) -> List[Beam]:
    """Standard beam search from `prefix`, best beam first. Scores are summed log-probabilities.

    A beam is forked only when two or more of its continuations survive a step, so unchanged
    beams keep growing their own tail and the number of shared segments stays small.
    `prefix` must have been fed and is left unchanged.
    """
    if prefix.logits is None:
        raise ValueError("feed() the prefix branch first")
    if stop_tokens is None and session.tokenizer is not None:
        stop_tokens = set(getattr(session.tokenizer, "eos_token_ids", []) or [])
    stop_tokens = stop_tokens or set()

    live = [Beam([], 0.0, prefix.fork(1)[0])]
    finished: List[Beam] = []
    for _ in range(max_tokens):
        lp = _logprobs(mx.stack([b.branch.logits for b in live]))  # (n, vocab)
        total = lp + mx.array([b.logprob for b in live])[:, None]
        flat = total.reshape(-1)
        k = min(width, flat.size)
        top = mx.argpartition(-flat, kth=k - 1)[:k]
        top = top[mx.argsort(-flat[top])]
        mx.eval(top, flat)
        V = lp.shape[1]
        picks = [(int(i) // V, int(i) % V, float(flat[int(i)].item())) for i in top.tolist()]

        children = {}  # parent index -> [(token, score)]
        for pi, tok, sc in picks:
            children.setdefault(pi, []).append((tok, sc))
        new_live, to_step, step_tokens = [], [], []
        for pi, beam in enumerate(live):
            kids = children.get(pi, [])
            if not kids:
                beam.branch.free()
                continue
            branches = [beam.branch] if len(kids) == 1 else beam.branch.fork(len(kids))
            if len(kids) > 1:
                beam.branch.free()
            for br, (tok, sc) in zip(branches, kids):
                nb = Beam(beam.tokens + [tok], sc, br)
                if tok in stop_tokens:
                    nb.done, nb.branch = True, None
                    br.free()
                    finished.append(nb)
                else:
                    new_live.append(nb)
                    to_step.append(br)
                    step_tokens.append(tok)
        if not new_live:
            live = []
            break
        session.step(to_step, step_tokens)
        live = new_live
        if len(finished) >= width and finished and max(b.logprob for b in finished) >= max(b.logprob for b in live):
            break  # no live beam can beat the best finished one (scores only decrease)
    for b in live:
        b.branch.free()
        b.branch = None
    return sorted(finished + live, key=lambda b: b.logprob, reverse=True)[:width]
