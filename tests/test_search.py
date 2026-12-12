"""score() and beam_search() against plain mlx-lm with a deep-copied cache per candidate / beam."""

import copy

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from kvbranch import Session, beam_search, score
from tests.test_api import MODEL, toks


def lp(logits):
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def ref_score(prefix, cont):
    cache = make_prompt_cache(MODEL)
    logits = MODEL(mx.array(prefix)[None], cache=cache)[0, -1]
    total = lp(logits)[cont[0]]
    if len(cont) > 1:
        out = MODEL(mx.array(cont[:-1])[None], cache=cache)[0]
        total = total + mx.take_along_axis(lp(out), mx.array(cont[1:])[:, None], axis=-1).sum()
    return total.item()


def ref_beam(prefix, width, max_tokens, stop):
    cache = make_prompt_cache(MODEL)
    logits = MODEL(mx.array(prefix)[None], cache=cache)[0, -1]
    live = [([], 0.0, cache, logits)]
    finished = []
    for _ in range(max_tokens):
        total = mx.stack([lp(l) for *_, l in live]) + mx.array([s for _, s, _, _ in live])[:, None]
        flat = total.reshape(-1)
        k = min(width, flat.size)
        top = mx.argpartition(-flat, kth=k - 1)[:k]
        top = top[mx.argsort(-flat[top])]
        V = total.shape[1]
        new_live = []
        for i in top.tolist():
            pi, tok, sc = i // V, i % V, flat[i].item()
            seq, _, c, _ = live[pi]
            if tok in stop:
                finished.append((seq + [tok], sc))
                continue
            c2 = copy.deepcopy(c)
            l2 = MODEL(mx.array([[tok]]), cache=c2)[0, -1]
            new_live.append((seq + [tok], sc, c2, l2))
        live = new_live
        if not live:
            break
        if len(finished) >= width and max(s for _, s in finished) >= max(s for _, s, _, _ in live):
            break
    return sorted(finished + [(q, s) for q, s, _, _ in live], key=lambda x: x[1], reverse=True)[:width]


def test_score_matches_plain():
    s = Session(MODEL)
    prefix = toks(60, 250)
    conts = [toks(61, 1), toks(62, 5), toks(63, 3), toks(64, 8), toks(65, 2)]
    root = s.new_branch()
    root.feed(prefix)
    pos = root.position
    got = score(s, root, conts, batch_size=3)  # two batches, uneven lengths
    for g, c in zip(got, conts):
        assert abs(g - ref_score(prefix, c)) < 2e-3, (g, ref_score(prefix, c))
    assert root.position == pos  # prefix unchanged


def test_beam_search_matches_plain():
    s = Session(MODEL)
    prefix = toks(70, 200)
    root = s.new_branch()
    root.feed(prefix)
    free_run = beam_search(s, root, width=3, max_tokens=8, stop_tokens=set())
    stop = {free_run[1].tokens[2], free_run[2].tokens[4]}  # tokens beams really pick, so some finish early
    got = beam_search(s, root, width=3, max_tokens=8, stop_tokens=stop)
    assert any(b.done for b in got), "test should exercise finished beams"
    ref = ref_beam(prefix, 3, 8, stop)
    assert [b.tokens for b in got] == [q for q, _ in ref]
    for b, (_, sc) in zip(got, ref):
        assert abs(b.logprob - sc) < 2e-3
