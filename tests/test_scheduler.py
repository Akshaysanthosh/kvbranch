"""Parallel requests: same output as one at a time, fair, and isolated from each other's failures."""

import mlx.core as mx
import pytest

from kvbranch import Session
from kvbranch.scheduler import Engine, Request
from tests.test_api import MODEL, reference, toks


def drain(req):
    out, reasons = [[] for _ in range(req.n)], [None] * req.n
    while not req.events.empty():
        ev = req.events.get()
        if ev is None:
            return out, reasons
        if isinstance(ev, Exception):
            raise ev
        out[ev[0]].append(ev[1])
        reasons[ev[0]] = ev[2]
    raise AssertionError("request did not finish")


def finish(eng):
    for _ in range(10_000):
        eng.turn()
        if eng.inbox.empty() and not (eng.waiting or eng.reading or eng.running):
            return
    raise AssertionError("engine never went idle")


def test_parallel_equals_one_at_a_time():
    eng = Engine(Session(MODEL))
    system = toks(100, 300)
    prompts = [system + toks(101 + i, 3 + 7 * i) for i in range(4)] + [toks(110, 2500), toks(111, 9)]
    reqs = [eng.submit(Request(p, max_tokens=4 + 3 * i)) for i, p in enumerate(prompts)]
    finish(eng)
    for i, (p, r) in enumerate(zip(prompts, reqs)):
        (out,), (reason,) = drain(r)
        assert out == reference(p, 4 + 3 * i)[0] and reason == "length"
    assert [r.cached_tokens for r in reqs] == [0, 300, 300, 300, 0, 0]  # submitted together, prefix still shared


def test_seeded_samples_do_not_depend_on_the_batch():
    ask = lambda: Request(toks(120, 30), n=3, max_tokens=8, temperature=1.0, top_p=0.9, seed=5)
    alone = Engine(Session(MODEL))
    a = alone.submit(ask())
    finish(alone)
    busy = Engine(Session(MODEL))
    busy.submit(Request(toks(121, 40), n=2, max_tokens=12, temperature=0.7, seed=9))
    busy.submit(Request(toks(122, 10), max_tokens=12))
    b = busy.submit(ask())
    finish(busy)
    outs = drain(a)[0]
    assert outs == drain(b)[0] and len({tuple(o) for o in outs}) == 3


def test_short_request_finishes_during_a_long_one():
    eng = Engine(Session(MODEL))
    long = eng.submit(Request(toks(130, 20), max_tokens=200))
    for _ in range(5):
        eng.turn()
    short = eng.submit(Request(toks(131, 20), max_tokens=3))
    for _ in range(6):
        eng.turn()
    assert drain(short)[0][0] == reference(toks(131, 20), 3)[0]
    assert any(c.req is long for c in eng.running)
    finish(eng)


def test_decoding_continues_while_a_long_prompt_is_read():
    eng = Engine(Session(MODEL))
    a = eng.submit(Request(toks(132, 20), max_tokens=50))
    eng.turn()
    b = eng.submit(Request(toks(133, 2000), max_tokens=2))
    before = len(eng.running[0].tokens)
    eng.turn()
    assert eng.reading and eng.reading[0] is b and len(eng.running[0].tokens) == before + 1
    finish(eng)
    assert drain(a)[0][0] == reference(toks(132, 20), 50)[0]


def test_cancel_frees_the_branch_and_spares_others():
    eng = Engine(Session(MODEL))
    a, b = (eng.submit(Request(toks(140 + i, 20), max_tokens=30)) for i in range(2))
    reading = eng.submit(Request(toks(142, 3000), max_tokens=5))
    for _ in range(4):
        eng.turn()
    branches = [c.branch for c in eng.running if c.req is a] + [eng.reading[1]]
    a.cancel()
    reading.cancel()
    eng.turn()
    assert not any(br.alive for br in branches) and len(eng.running) == 1
    finish(eng)
    assert drain(b)[0][0] == reference(toks(141, 20), 30)[0]


def test_one_failure_does_not_end_the_others(monkeypatch):
    s = Session(MODEL)
    eng = Engine(s)
    good, bad = (eng.submit(Request(toks(150 + i, 20), max_tokens=12)) for i in range(2))
    for _ in range(3):
        eng.turn()
    doomed = next(c.branch for c in eng.running if c.req is bad)
    step = s.step

    def flaky(branches, tokens):
        if doomed in branches:
            raise RuntimeError("boom")
        return step(branches, tokens)

    monkeypatch.setattr(s, "step", flaky)
    finish(eng)
    assert drain(good)[0][0] == reference(toks(150, 20), 12)[0]
    with pytest.raises(RuntimeError, match="boom"):
        drain(bad)


def test_branch_limit_queues_requests():
    eng = Engine(Session(MODEL), max_branches=2)
    reqs = [eng.submit(Request(toks(160 + i, 10), max_tokens=5)) for i in range(5)]
    most = 0
    while not eng.inbox.empty() or eng.waiting or eng.reading or eng.running:
        eng.turn()
        most = max(most, len(eng.running))
    assert most <= 2
    for i, r in enumerate(reqs):
        assert drain(r)[0][0] == reference(toks(160 + i, 10), 5)[0]
    with pytest.raises(ValueError, match="n must be"):
        eng.submit(Request([1], n=3))


def test_memory_limit():
    s = Session(MODEL)
    probe = s.new_branch()
    probe.feed([1])
    per = probe.snapshot().path[0].nbytes
    eng = Engine(s, memory_bytes=per * 1600)
    old = eng.submit(Request(toks(170, 600), max_tokens=4))
    finish(eng)
    a = eng.submit(Request(toks(171, 900), max_tokens=4))  # only fits once the cached entry is dropped
    b = eng.submit(Request(toks(172, 900), max_tokens=4))  # has to wait for a
    huge = eng.submit(Request(toks(173, 3000), max_tokens=4))
    finish(eng)
    assert drain(old) and drain(a)[0][0] == reference(toks(171, 900), 4)[0]
    assert drain(b)[0][0] == reference(toks(172, 900), 4)[0]
    with pytest.raises(MemoryError, match="doesn't fit"):
        drain(huge)


def limited(tokens):
    s = Session(MODEL)
    probe = s.new_branch()
    probe.feed([1])
    return Engine(s, memory_bytes=probe.snapshot().path[0].nbytes * tokens)


def test_small_overlap_with_a_huge_entry_still_fits():
    eng = limited(3200)
    shared = toks(190, 200)
    eng.submit(Request(shared + toks(191, 2300), max_tokens=2))
    finish(eng)
    p = shared + toks(192, 1500)  # fits by itself, but not beside the old 2,500-token buffer
    r = eng.submit(Request(p, max_tokens=4))
    finish(eng)
    assert drain(r)[0][0] == reference(p, 4)[0]


def test_waiting_for_memory_does_not_empty_the_cache():
    eng = limited(2000)
    old = toks(193, 300)
    eng.submit(Request(old, max_tokens=1))
    finish(eng)
    eng.submit(Request(toks(194, 900), max_tokens=40))
    eng.turn()
    big = eng.submit(Request(toks(195, 1500), max_tokens=4))  # must wait whatever is evicted
    eng.turn()
    assert eng.waiting and tuple(old) in eng.cache.items
    finish(eng)
    assert drain(big)[0][0] == reference(toks(195, 1500), 4)[0]


def test_finished_choice_stops_and_is_cached():
    eng = Engine(Session(MODEL))
    p = toks(180, 20)
    r = eng.submit(Request(p, max_tokens=100))
    for _ in range(5):
        eng.turn()
    r.finish(0)
    eng.turn()
    assert not eng.running
    said = []
    while (ev := r.events.get()) is not None:
        said.append(ev[1])
    turn2 = p + said + toks(181, 3)
    (out,) = [[t for _, t, _ in eng.stream(turn2, max_tokens=4)]]
    assert eng.last_cache_hit == len(p) + len(said) and out == reference(turn2, 4)[0]
