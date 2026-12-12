"""Run the spike pipeline on a random-weight Qwen3 with real 8B layer shapes (no download needed).
Speeds are meaningless here; this only checks plumbing and fork-vs-unforked equivalence."""
import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.qwen3 import Model, ModelArgs

import spike


class FakeTok:
    def encode(self, text, add_special_tokens=True):
        return [b % 1000 + 10 for b in text.encode()]

    def decode(self, ids):
        return " ".join(map(str, ids))


args = ModelArgs(model_type="qwen3", hidden_size=4096, num_hidden_layers=4, intermediate_size=12288,
                 num_attention_heads=32, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
                 vocab_size=151936, max_position_embeddings=40960, rope_theta=1000000.0,
                 tie_word_embeddings=False)
mx.random.seed(0)
model = Model(args)
model.update(tree_map(lambda p: p.astype(mx.bfloat16), model.parameters()))
spike.main((model, FakeTok()), ["--ctx", "2048", "--branches", "8", "--gen", "16", "--out", "results/debug"])
