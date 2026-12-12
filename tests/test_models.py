"""Fork / nested fork / rollback equivalence for each supported architecture, on tiny random float32 models.
Run: .venv/bin/pytest tests/test_models.py
"""

import importlib

import mlx.core as mx
import pytest
from mlx.utils import tree_map
from mlx_lm.models.cache import make_prompt_cache

from kvbranch import Session

COMMON = dict(hidden_size=128, num_hidden_layers=2, intermediate_size=256, num_attention_heads=4,
              num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=300, max_position_embeddings=4096,
              rope_theta=10000.0, tie_word_embeddings=False)

ARCHS = {
    "qwen3_moe": dict(head_dim=32, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
                      mlp_only_layers=[], moe_intermediate_size=64, norm_topk_prob=True),
}


def build(model_type):
    mod = importlib.import_module(f"mlx_lm.models.{model_type}")
    mx.random.seed(0)
    model = mod.Model(mod.ModelArgs(model_type=model_type, **COMMON, **ARCHS[model_type]))
    model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))
    mx.eval(model.parameters())
    return model


def toks(seed, n, vocab=COMMON["vocab_size"]):
    mx.random.seed(seed)
    return mx.random.randint(0, vocab, (n,)).tolist()


def reference(model, tokens, n_new):
    cache = make_prompt_cache(model)
    logits = model(mx.array(tokens)[None], cache=cache)[0, -1]
    out = []
    for _ in range(n_new):
        t = int(mx.argmax(logits).item())
        out.append(t)
        logits = model(mx.array([[t]]), cache=cache)[0, -1]
    return out, logits


def check(model, out, branch, tokens, n_new):
    ref, last = reference(model, tokens, n_new)
    assert out == ref, (out, ref)
    assert mx.max(mx.abs(branch.logits - last)).item() < 2e-4


@pytest.mark.parametrize("model_type", sorted(ARCHS))
def test_fork_nested_rollback(model_type):
    model = build(model_type)
    s = Session(model)
    ctx = toks(1, 300)
    root = s.new_branch()
    root.feed(ctx)
    a, b, c = root.fork(3)
    sfx = {a: toks(10, 3), b: toks(11, 7), c: toks(12, 1)}  # uneven lengths
    for br, t in sfx.items():
        br.feed(t)
    snap = a.snapshot()
    outs = s.generate([a, b, c], 6)
    for br, out in zip([a, b, c], outs):
        check(model, out, br, ctx + sfx[br], 6)

    a1, a2 = a.fork(2)  # nested: path = ctx segment + a's segment + a's generated tail
    a1.feed(toks(20, 2))
    o1 = s.generate([a1, a2, b], 4)
    check(model, o1[0], a1, ctx + sfx[a] + outs[0] + toks(20, 2), 4)

    a.rollback(snap)
    assert s.generate([a], 6)[0] == outs[0]
