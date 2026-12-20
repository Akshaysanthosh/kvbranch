"""API tests on a small random-weight float32 Qwen3 (no download).
Each forked / rolled-back / batched result must equal a plain mlx-lm run on the same tokens.
Run: .venv/bin/python -m tests.test_api
"""

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs

from kvbranch import Session

ARGS = ModelArgs(model_type="qwen3", hidden_size=256, num_hidden_layers=3, intermediate_size=512,
                 num_attention_heads=8, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6,
                 vocab_size=512, max_position_embeddings=4096, rope_theta=10000.0,
                 tie_word_embeddings=False)


def make_model():
    mx.random.seed(0)
    m = Model(ARGS)
    m.update(tree_map(lambda p: p.astype(mx.float32), m.parameters()))
    mx.eval(m.parameters())
    return m


MODEL = make_model()


def toks(seed, n):
    mx.random.seed(seed)
    return mx.random.randint(0, ARGS.vocab_size, (n,)).tolist()


def reference(tokens, n_new):
    """Plain mlx-lm: prefill everything, then greedy decode n_new tokens.
    Returns (tokens, logits after the prompt, logits after the last generated token)."""
    cache = make_prompt_cache(MODEL)
    logits = MODEL(mx.array(tokens)[None], cache=cache)[0, -1]
    first = logits
    out = []
    for _ in range(n_new):
        t = int(mx.argmax(logits).item())
        out.append(t)
        logits = MODEL(mx.array([[t]]), cache=cache)[0, -1]
    return out, first, logits


def check(session_out, branch, tokens, n_new):
    ref, _, last = reference(tokens, n_new)
    assert session_out == ref, (session_out, ref)
    assert close(branch.logits, last), "logits differ from plain mlx-lm"


def close(a, b, tol=2e-4):
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item() < tol


def test_single_branch():
    s = Session(MODEL)
    ctx = toks(1, 300)
    b = s.new_branch()
    b.feed(ctx)
    _, ref_logits, _ = reference(ctx, 12)
    assert close(b.logits, ref_logits)
    check(s.generate([b], 12)[0], b, ctx, 12)


def test_fork_batched_uneven():
    s = Session(MODEL)
    ctx = toks(2, 500)
    root = s.new_branch()
    root.feed(ctx)
    kids = root.fork(3)
    suffixes = [toks(10, 3), toks(11, 7), toks(12, 1)]  # different lengths -> different positions
    for k, sfx in zip(kids, suffixes):
        k.feed(sfx)
    outs = s.generate(kids, 10)
    for k, sfx, out in zip(kids, suffixes, outs):
        check(out, k, ctx + sfx, 10)


def test_nested_fork():
    s = Session(MODEL)
    ctx = toks(3, 400)
    root = s.new_branch()
    root.feed(ctx)
    a, b = root.fork(2)
    a.feed(toks(20, 5))
    a_gen = s.generate([a], 6)[0]
    a1, a2 = a.fork(2)
    a1.feed(toks(21, 4))
    a2.feed(toks(22, 2))
    b.feed(toks(23, 3))
    outs = s.generate([a1, a2, b], 8)  # three different segment paths in one batch
    base_a = ctx + toks(20, 5) + a_gen
    check(outs[0], a1, base_a + toks(21, 4), 8)
    check(outs[1], a2, base_a + toks(22, 2), 8)
    check(outs[2], b, ctx + toks(23, 3), 8)


def test_snapshot_rollback():
    s = Session(MODEL)
    ctx = toks(4, 350)
    b = s.new_branch()
    b.feed(ctx)
    snap = b.snapshot()
    first = s.generate([b], 9)[0]
    b.feed(toks(30, 4))
    s.generate([b], 5)
    b.rollback(snap)
    assert b.position == len(ctx)
    again = s.generate([b], 9)[0]
    assert again == first
    check(again, b, ctx, 9)


def test_rollback_to_other_branch_snapshot():
    s = Session(MODEL)
    ctx = toks(5, 200)
    a = s.new_branch()
    a.feed(ctx)
    other = a.fork(1)[0]
    other.feed(toks(40, 6))
    snap = other.snapshot()
    a.rollback(snap)  # "checkout" another branch's state
    check(s.generate([a], 6)[0], a, ctx + toks(40, 6), 6)


def test_memory_shared_once():
    s = Session(MODEL)
    root = s.new_branch()
    root.feed(toks(6, 1000))
    kids = root.fork(8)
    for i, k in enumerate(kids):
        k.feed(toks(50 + i, 2))
    m = s.memory(kids)
    assert m["segments"] == 1
    assert m["naive_copy_bytes"] > 6 * m["shared_bytes"]


def test_free_and_errors():
    s = Session(MODEL)
    b = s.new_branch()
    b.feed(toks(7, 10))
    b.free()
    try:
        b.fork(1)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    try:
        s.generate([s.new_branch()], 1)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_save_load_snapshot(tmp_path=None):
    import os, tempfile
    d = tmp_path or tempfile.mkdtemp()
    s = Session(MODEL)
    ctx = toks(8, 300)
    b = s.new_branch()
    b.feed(ctx[:200])
    c = b.fork(1)[0]
    c.feed(ctx[200:])  # two segments: saved merged
    path = os.path.join(str(d), "ctx.safetensors")
    s.save(c.snapshot(), path)

    s2 = Session(MODEL)  # a fresh session, as in a new process
    loaded = s2.load(path)
    assert loaded.position == len(ctx)
    kids = [s2.new_branch(loaded) for _ in range(2)]
    kids[0].feed(toks(81, 3))
    kids[1].feed(toks(82, 5))
    outs = s2.generate(kids, 6)
    check(outs[0], kids[0], ctx + toks(81, 3), 6)
    check(outs[1], kids[1], ctx + toks(82, 5), 6)

    other = make_model()  # same shapes, re-seeded: identical weights, so it loads
    Session(other).load(path)
    other.update(tree_map(lambda p: p + 1.0, other.parameters()))
    try:
        Session(other).load(path)
        raise AssertionError("expected ValueError for a different model")
    except ValueError:
        pass


def test_compact_is_exact():
    s = Session(MODEL)
    ctx = toks(9, 300)
    root = s.new_branch()
    root.feed(ctx)
    base = root.snapshot()
    a, b = root.fork(2)
    for i in range(4):  # many small segments, as repeated snapshots leave behind
        a.feed(toks(90 + i, 2))
        a.snapshot()
        b.feed(toks(90 + i, 2))
    assert len(a.path) == 5
    a.compact(keep=base)
    assert len(a.path) == 2 and a.path[0] is base.path[0]  # shared context still shared
    oa, ob = s.generate([a, b], 6)
    assert oa == ob
    check(oa, a, ctx + sum((toks(90 + i, 2) for i in range(4)), []), 6)
    try:
        b.compact(keep=a.snapshot())
        raise AssertionError("expected ValueError for a snapshot that is not a prefix")
    except ValueError:
        pass


def test_quantized_snapshot(tmp_path=None):
    import os, tempfile
    s = Session(MODEL)
    root = s.new_branch()
    root.feed(toks(5, 500))
    full = root.snapshot()

    def decode(snap):
        kids = [s.new_branch(snap) for _ in range(3)]
        for i, k in enumerate(kids):
            k.feed(toks(50 + i, 1 + 2 * i))
        s.step(kids, [5, 6, 7])  # decode path: quantized matmuls on the shared segment
        return mx.stack([k.logits for k in kids])

    ref = decode(full)
    q8 = s.compact(full, bits=8)
    assert q8.path[0].nbytes < 0.35 * full.path[0].nbytes
    got = decode(q8)
    assert mx.abs(got - ref).max().item() < 0.02
    assert (mx.argmax(got, -1) == mx.argmax(ref, -1)).all().item()

    path = os.path.join(str(tmp_path or tempfile.mkdtemp()), "q8.safetensors")
    s.save(q8, path)
    loaded = s.load(path)
    assert loaded.path[0].bits == 8
    assert mx.array_equal(decode(loaded), got)


def test_long_segment_split():
    ctx = toks(13, 4100)  # attended in slices of 2048, 2048 and 4 keys
    s = Session(MODEL)
    root = s.new_branch()
    root.feed(ctx)
    a, b = root.fork(2)
    a.feed(toks(14, 2))
    b.feed(toks(15, 5))
    oa, ob = s.generate([a, b], 5)
    check(oa, a, ctx + toks(14, 2), 5)
    check(ob, b, ctx + toks(15, 5), 5)


def test_unsupported_model():
    class Fake:
        class args:
            model_type = "gemma3n"  # shares K/V between layers: not supported yet
        layers = []
    try:
        Session(Fake())
        raise AssertionError("expected NotImplementedError")
    except NotImplementedError:
        pass



def test_temperature_sampling_reproducible():
    from kvbranch.core import make_sampler

    def run():
        s = Session(MODEL)
        root = s.new_branch()
        root.feed(toks(3, 40))

        a, b, c = root.fork(3)
        a.feed(toks(20, 5))
        b.feed(toks(21, 3))
        c.feed(toks(22, 7))

        mx.random.seed(42)
        return s.generate(
            [a, b, c], 8,
            sampler=make_sampler(0.8),
        )

    first = run()
    second = run()

    assert len(first) == 3
    assert all(len(tokens) == 8 for tokens in first)
    assert first == second


def test_top_p_sampling():
    from kvbranch.core import make_sampler

    logits = mx.array([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ])

    sampler = make_sampler(0.8, top_p=0.5)

    mx.random.seed(42)
    for _ in range(10):
        result = sampler(logits)
        mx.eval(result)
        assert result.shape == (3,)
        assert result.tolist() == [0, 1, 2]


def test_top_p_retains_multiple_tokens():
    from kvbranch.core import make_sampler

    logits = mx.array([[2.0, 2.0, 0.0, 0.0]])
    sampler = make_sampler(1.0, top_p=0.8)

    mx.random.seed(42)
    observed = set()

    for _ in range(64):
        result = sampler(logits)
        mx.eval(result)
        observed.add(result.item())

    assert observed == {0, 1}


def test_top_p_branch_generation():
    from kvbranch.core import make_sampler

    s = Session(MODEL)
    root = s.new_branch()
    root.feed(toks(3, 40))

    a, b = root.fork(2)
    a.feed(toks(20, 5))
    b.feed(toks(21, 3))

    mx.random.seed(42)
    outputs = s.generate(
        [a, b], 8,
        sampler=make_sampler(0.8, top_p=0.9),
    )

    assert len(outputs) == 2
    assert all(len(tokens) == 8 for tokens in outputs)
    assert all(
        0 <= token < ARGS.vocab_size
        for tokens in outputs
        for token in tokens
    )


def test_sampler_invalid_top_p():
    from kvbranch.core import make_sampler

    for value in (0.0, -0.1, 1.1, float("nan")):
        try:
            make_sampler(0.8, top_p=value)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Expected ValueError for top_p={value}"
            )


def test_sampler_greedy_compatibility():
    from kvbranch.core import make_sampler

    logits = mx.array([
        [1.0, 5.0, 2.0],
        [5.0, 1.0, 2.0],
    ])

    assert make_sampler()(logits).tolist() == [1, 0]
    assert make_sampler(0.0, top_p=0.9)(
        logits
    ).tolist() == [1, 0]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} passed")
