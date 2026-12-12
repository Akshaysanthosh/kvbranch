"""Engine (server core): fork-based n, prefix cache reuse, against plain mlx-lm greedy decoding."""

import mlx.core as mx

from kvbranch import Session
from kvbranch.server import Engine
from tests.test_api import MODEL, reference, toks


def run(engine, prompt, **kw):
    out = {}
    for i, t, r in engine.stream(prompt, **kw):
        out.setdefault(i, []).append(t)
    return [out[i] for i in sorted(out)]


def test_engine_matches_plain_and_reuses_prefix():
    eng = Engine(Session(MODEL))
    system = toks(30, 300)
    p1 = system + toks(31, 5)
    (o1,) = run(eng, p1, max_tokens=6)
    assert o1 == reference(p1, 6)[0]
    assert eng.last_cache_hit == 0

    (again,) = run(eng, p1, max_tokens=6)  # whole prompt cached
    assert again == o1 and eng.last_cache_hit == len(p1)

    turn2 = p1 + o1[:-1] + toks(32, 4)  # next chat turn: conversation so far + new message
    (o2,) = run(eng, turn2, max_tokens=5)
    assert eng.last_cache_hit == len(p1) + len(o1) - 1
    assert o2 == reference(turn2, 5)[0]

    p3 = system + toks(33, 3)  # shares only the system prompt with cached entries
    run(eng, p3, max_tokens=2)
    assert eng.last_cache_hit == 0  # no cached entry is a prefix: the system prompt alone was never cached


def test_engine_n_and_stop():
    eng = Engine(Session(MODEL))
    p = toks(40, 200)
    greedy = reference(p, 6)[0]
    outs = run(eng, p, n=3, max_tokens=6)  # temperature 0: all three equal the greedy output
    assert outs == [greedy] * 3
    outs = run(eng, p, max_tokens=6, stop_tokens={greedy[2]})
    assert outs == [greedy[:3]]  # stops on (and reports) the stop token

    mx.random.seed(0)
    a = run(eng, p, n=4, max_tokens=8, temperature=1.0, seed=7)
    b = run(eng, p, n=4, max_tokens=8, temperature=1.0, seed=7)
    assert a == b and len({tuple(x) for x in a}) > 1  # seeded, and the samples differ
