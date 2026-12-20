"""Engine (server core): fork-based n, prefix cache reuse, against plain mlx-lm greedy decoding."""

import mlx.core as mx

from kvbranch import Session
from kvbranch.server import App, Engine
from tests.test_api import MODEL, reference, toks
from tests.test_models import build
from tests.test_models import reference as hybrid_reference
from tests.test_models import toks as small_toks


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
    (o3,) = run(eng, p3, max_tokens=5)
    assert eng.last_cache_hit == len(system)
    assert o3 == reference(p3, 5)[0]


def test_agents_share_one_system_prompt():
    eng = Engine(Session(MODEL))
    system = toks(50, 500)
    for i in range(4):
        p = system + toks(60 + i, 20)
        (o,) = run(eng, p, max_tokens=6)
        assert eng.last_cache_hit == (len(system) if i else 0)
        assert o == reference(p, 6)[0]
    # one shared piece, not one per agent: decoding the agents together attends it once
    assert len({snap.path[0].id for snap in eng.cache.items.values()}) == 1
    assert all(snap.path[0].length == len(system) for snap in eng.cache.items.values())

    (o,) = run(eng, system, max_tokens=6)  # exactly the shared part: no logits saved there, one token is fed
    assert eng.last_cache_hit == len(system) - 1 and o == reference(system, 6)[0]


def test_short_overlap_is_not_split():
    eng = Engine(Session(MODEL))
    common = toks(51, 40)
    run(eng, common + toks(52, 30), max_tokens=2)
    run(eng, common + toks(53, 30), max_tokens=2)
    assert eng.last_cache_hit == 0


def test_split_segment():
    s = Session(MODEL)
    br = s.new_branch()
    br.feed(toks(54, 300))
    for bits in (None, 8):
        snap = s.compact(br.snapshot(), bits=bits)
        seg = snap.path[0]
        a, b = seg.split(130)
        assert (a.length, b.length) == (130, 170) and a.nbytes + b.nbytes == seg.nbytes
        for whole, x, y in zip(seg.kv(0), a.kv(0), b.kv(0)):
            assert mx.array_equal(whole, mx.concatenate([x, y], axis=2))
        more, outs = toks(55, 5), []
        for path in ((seg,), (a, b), (a.detach(), b)):
            x = s.new_branch(type(snap)(path, None))
            x.feed(more)
            outs.append(s.generate([x], 5)[0])
        assert outs[0] == outs[1] == outs[2]


def test_eviction_releases_split_buffers():
    eng = Engine(Session(MODEL), cache_bytes=1)  # room for the newest entry only
    system = toks(56, 200)
    run(eng, system + toks(57, 3000), max_tokens=1)
    big = eng.cache.nbytes()
    p = system + toks(58, 10)
    (o,) = run(eng, p, max_tokens=5)
    assert eng.last_cache_hit == len(system) and o == reference(p, 5)[0]
    assert len(eng.cache.items) == 1 and eng.cache.nbytes() < big / 4
    (again,) = run(eng, p, max_tokens=5)
    assert again == o


def test_hybrid_reuses_saved_points():
    model = build("qwen3_5")
    eng = Engine(Session(model))
    system = small_toks(70, 200)
    for i in range(3):
        p = system + small_toks(71 + i, 12)
        (o,) = run(eng, p, max_tokens=5, save_at=[len(system)])
        assert eng.last_cache_hit == (len(system) if i else 0)
        assert o == hybrid_reference(model, [system, p[len(system):]], 5)[0]


class Words:
    """A minimal chat tokenizer: one token per character, ChatML-like."""

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize, **kw):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in msgs) + ("<assistant>" if add_generation_prompt else "")
        return [ord(c) for c in text]


def test_save_points():
    app = App(None, Words(), "m")
    req = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}
    text = "<system>be brief</><user>hi</><assistant>"
    assert app.save_points([ord(c) for c in text], req) == [text.index("hi"), text.index("<assistant>")]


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
