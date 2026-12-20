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

# Hybrid (gated delta net) layers: 4 layers, every 2nd one full attention.
LINEAR = dict(num_hidden_layers=4, full_attention_interval=2, head_dim=32, linear_num_value_heads=4,
              linear_num_key_heads=2, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
              partial_rotary_factor=0.25)
MOE = dict(num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
           moe_intermediate_size=64, norm_topk_prob=True)

ARCHS = {
    "qwen3_moe": dict(head_dim=32, **MOE),
    "qwen3_next": dict(LINEAR, **MOE, shared_expert_intermediate_size=64),
    "qwen3_5": dict(LINEAR),
    "qwen3_5_moe": dict(LINEAR, **MOE, shared_expert_intermediate_size=64),
    # Mamba / short-conv hybrids: full configs (their field names differ from COMMON's).
# SSM state sizes must be multiples of 32: mlx-lm's single-step Mamba2 kernel splits the state
# across 32 threads and leaves it unwritten for smaller sizes (real models use 128).
    "lfm2": dict(_full=True, vocab_size=300, hidden_size=128, num_hidden_layers=4, num_attention_heads=4,
                 num_key_value_heads=2, max_position_embeddings=4096, norm_eps=1e-5, conv_bias=False, block_dim=128,
                 block_multiple_of=64, block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=False, block_ff_dim=256, conv_L_cache=3,
                 rope_theta=10000.0, full_attn_idxs=[1, 3]),
    "nemotron_h": dict(_full=True, vocab_size=300, hidden_size=128, intermediate_size=256, max_position_embeddings=4096,
                       num_attention_heads=4, num_key_value_heads=2, attention_bias=False, mamba_num_heads=8,
                       mamba_head_dim=16, mamba_proj_bias=False, ssm_state_size=32, conv_kernel=4, n_groups=1,
                       mlp_bias=False, layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
                       hybrid_override_pattern=["M", "*", "-", "M", "*", "-"], head_dim=32),
    "granitemoehybrid": dict(_full=True, vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                             max_position_embeddings=4096, num_attention_heads=4, num_key_value_heads=2,
                             attention_bias=False, embedding_multiplier=1.0, attention_multiplier=0.1767767,
                             logits_scaling=1.0, residual_multiplier=1.0,
                             layer_types=["mamba", "attention", "mamba", "attention"], rms_norm_eps=1e-6,
                             num_local_experts=0, shared_intermediate_size=256, mamba_n_heads=8, mamba_d_head=16,
                             mamba_proj_bias=False, mamba_d_state=32, mamba_d_conv=4, mamba_n_groups=1,
                             mamba_conv_bias=True, tie_word_embeddings=False),
    # Sliding windows, short enough that every test context runs past them.
    "gemma3_text": dict(num_hidden_layers=4, head_dim=32, query_pre_attn_scalar=32, sliding_window=24,
                        sliding_window_pattern=3, rope_local_base_freq=10000.0),
    "gpt_oss": dict(num_hidden_layers=4, head_dim=32, sliding_window=24, num_local_experts=4, num_experts_per_tok=2,
                    layer_types=["sliding_attention", "full_attention"] * 2),
}
WINDOWED = ["gemma3_text", "gpt_oss"]


def build(model_type):
    mod = importlib.import_module(f"mlx_lm.models.{model_type}")
    mx.random.seed(0)
    arch = dict(ARCHS[model_type])
    cfg = arch if arch.pop("_full", False) else {**COMMON, **arch}
    if model_type.startswith("qwen3_5"):  # config nests the text model
        args = mod.ModelArgs.from_dict({"model_type": model_type, "text_config": {"model_type": model_type, **cfg}})
    else:
        args = mod.ModelArgs.from_dict({"model_type": model_type, **cfg})
    model = mod.Model(args)
    model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))
    if model_type == "gpt_oss":  # zero by default, which would hide a missing sink
        for i, layer in enumerate(model.layers):
            layer.self_attn.sinks = mx.array([1.5, -0.5, 3.0, 0.5]) + i
    mx.eval(model.parameters())
    return model


def test_hybrid_state_is_per_branch():
    model = build("qwen3_5")
    s = Session(model)
    assert s.state_sizes  # recurrent layers detected
    root = s.new_branch()
    root.feed(toks(3, 50))
    a, b = root.fork(2)
    a.feed(toks(4, 5))
    i = next(iter(s.state_sizes))
    assert a.state[i][1] is not b.state[i][1]  # a moved on; b still holds the fork-time state
    assert b.state[i][1] is root.state[i][1]


def toks(seed, n, vocab=300):
    mx.random.seed(seed)
    return mx.random.randint(0, vocab, (n,)).tolist()


def reference(model, chunks, n_new):
    """Plain mlx-lm, fed in the same chunks kvbranch saw, so both run the same kernels."""
    cache = make_prompt_cache(model)
    for c in chunks:
        logits = model(mx.array(c)[None], cache=cache)[0, -1]
    out = []
    for _ in range(n_new):
        t = int(mx.argmax(logits).item())
        out.append(t)
        logits = model(mx.array([[t]]), cache=cache)[0, -1]
    return out, logits


def check(model, out, branch, chunks, n_new):
    ref, last = reference(model, chunks, n_new)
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
        check(model, out, br, [ctx, sfx[br]], 6)

    a1, a2 = a.fork(2)  # nested: path = ctx segment + a's segment + a's generated tail
    a1.feed(toks(20, 2))
    o1 = s.generate([a1, a2, b], 4)
    check(model, o1[0], a1, [ctx, sfx[a], *[[t] for t in outs[0]], toks(20, 2)], 4)

    a.rollback(snap)
    assert s.generate([a], 6)[0] == outs[0]


@pytest.mark.parametrize("model_type", ["qwen3_5", "nemotron_h"])
def test_hybrid_save_load(model_type, tmp_path=None):
    import os, tempfile

    model = build(model_type)
    s = Session(model)
    ctx = toks(1, 200)
    root = s.new_branch()
    root.feed(ctx)
    path = os.path.join(str(tmp_path or tempfile.mkdtemp()), "h.safetensors")
    s.save(root.snapshot(), path)
    s2 = Session(model)
    b = s2.new_branch(s2.load(path))  # recurrent state restored along with the attention K/V
    b.feed(toks(2, 3))
    out = s2.generate([b], 5)[0]
    check(model, out, b, [ctx, toks(2, 3)], 5)


@pytest.mark.parametrize("bits", [None, 8])
@pytest.mark.parametrize("model_type", WINDOWED)
def test_branches_around_the_window_edge(model_type, bits):
    """One shared segment seen whole, in part, and not at all, in the same batch."""
    model = build(model_type)
    s = Session(model)
    assert set(s.windows.values()) == {24} and len(s.windows) < s.n_layers
    root = s.new_branch()
    ctx = toks(200, 60)
    root.feed(ctx)
    snap = s.compact(root.snapshot(), bits=bits)
    own = [toks(201, 2), toks(202, 14), toks(203, 23), toks(204, 24), toks(205, 40)]
    kids = [s.new_branch(snap) for _ in own]
    for k, t in zip(kids, own):
        k.feed(t)
    outs = s.generate(kids, 12)
    if bits is None:
        for o, k, t in zip(outs, kids, own):
            check(model, o, k, [ctx, t], 12)
    else:  # close to, not identical to, full precision: compare with the same branch decoded alone
        for o, t in zip(outs, own):
            one = s.new_branch(snap)
            one.feed(t)
            assert s.generate([one], 12)[0] == o


@pytest.mark.parametrize("model_type", WINDOWED)
def test_rollback_and_cut_past_the_window(model_type):
    """Old keys are kept, so going back further than the window still gives exact results."""
    from kvbranch.core import Snapshot

    model = build(model_type)
    s = Session(model)
    br = s.new_branch()
    ctx = toks(210, 50)
    br.feed(ctx)
    snap = br.snapshot()
    br.feed(toks(211, 90))
    br.rollback(snap)
    check(model, s.generate([br], 8)[0], br, [ctx], 8)
    a, _ = snap.path[0].split(37)  # what the server does when two prompts share 37 tokens
    cut = s.new_branch(Snapshot((a,), None))
    more = toks(212, 30)
    cut.feed(more)
    check(model, s.generate([cut], 8)[0], cut, [ctx[:37], more], 8)


def test_long_window():
    """Windows longer than the sliced-attention threshold, on and past the edge."""
    ARCHS["_long"] = dict(ARCHS["gemma3_text"], sliding_window=4500)
    try:
        mod_cfg = ARCHS["gemma3_text"]
        ARCHS["gemma3_text"] = ARCHS["_long"]
        model = build("gemma3_text")
    finally:
        ARCHS["gemma3_text"] = mod_cfg
        del ARCHS["_long"]
    s = Session(model)
    root = s.new_branch()
    chunks = [toks(220, 2048), toks(221, 2048), toks(222, 700)]
    root.feed(sum(chunks, []))
    a, b = root.fork(2)
    more = toks(223, 9)
    b.feed(more)
    outs = s.generate([a, b], 6)
    check(model, outs[0], a, chunks, 6)
    check(model, outs[1], b, chunks + [more], 6)


def test_unknown_attention_argument_is_refused():
    import sys

    model = build("gemma3_text")
    s = Session(model)
    mod = sys.modules[type(model).__module__]
    orig = mod.scaled_dot_product_attention
    mod.scaled_dot_product_attention = lambda *a, **kw: orig(*a, **kw, bias=mx.array(1.0))
    try:
        with pytest.raises(NotImplementedError, match="bias"):
            s.new_branch().feed([1, 2])
    finally:
        mod.scaled_dot_product_attention = orig
