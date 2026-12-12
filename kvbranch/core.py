"""Branchable KV cache for mlx-lm models.

Model state is a path of immutable *segments* (shared, never copied) plus one private,
growable *tail* per branch. Forking or snapshotting freezes the tail into a new segment,
so both are O(layers) and allocate nothing. Attention runs once per unique segment for
every branch that contains it, and the partial results are merged with log-sum-exp
(cascade attention). A long shared context is therefore stored once and read once per
decode step, however many branches use it.

    session = Session(model, tokenizer)
    root = session.new_branch()
    root.feed(context_tokens)
    a, b, c = root.fork(3)
    a.feed(tok_a); b.feed(tok_b); c.feed(tok_c)
    outs = session.generate([a, b, c], max_tokens=64)   # batched decode
    snap = a.snapshot()
    ...
    a.rollback(snap)
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import mlx.core as mx

SUPPORTED_MODEL_TYPES = {"qwen3", "qwen3_moe", "qwen2", "llama", "mistral", "phi3", "granite", "olmo2"}
_TAIL_STEP = 256


# --------------------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------------------
class Segment:
    """Immutable K/V for a run of consecutive positions, one (1, Hkv, S, D) pair per layer."""

    _ids = itertools.count()

    def __init__(self, keys: List[mx.array], values: List[mx.array]):
        self.keys = keys
        self.values = values
        self.length = keys[0].shape[2]
        self.id = next(Segment._ids)

    @property
    def nbytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in zip(self.keys, self.values))


class Tail:
    """A branch's private, growable K/V (batch 1), preallocated in steps like mlx-lm's KVCache."""

    def __init__(self, n_layers: int):
        self.keys: List[Optional[mx.array]] = [None] * n_layers
        self.values: List[Optional[mx.array]] = [None] * n_layers
        self.length = 0  # committed length (all layers)

    def append(self, layer: int, k: mx.array, v: mx.array):
        L = k.shape[2]
        prev = self.length
        buf = self.keys[layer]
        if buf is None or prev + L > buf.shape[2]:
            cap = ((prev + L + _TAIL_STEP - 1) // _TAIL_STEP) * _TAIL_STEP
            nk = mx.zeros((1, k.shape[1], cap, k.shape[3]), k.dtype)
            nv = mx.zeros((1, v.shape[1], cap, v.shape[3]), v.dtype)
            if prev:
                nk[..., :prev, :] = buf[..., :prev, :]
                nv[..., :prev, :] = self.values[layer][..., :prev, :]
            self.keys[layer], self.values[layer] = nk, nv
        self.keys[layer][..., prev : prev + L, :] = k
        self.values[layer][..., prev : prev + L, :] = v

    def view(self, layer: int, length: int):
        return self.keys[layer][..., :length, :], self.values[layer][..., :length, :]

    def freeze(self) -> Optional[Segment]:
        if self.length == 0:
            return None
        n = self.length
        return Segment([k[..., :n, :] for k in self.keys], [v[..., :n, :] for v in self.values])

    @property
    def nbytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in zip(self.keys, self.values) if k is not None)


@dataclass(frozen=True)
class Snapshot:
    path: tuple
    logits: Optional[mx.array]

    @property
    def position(self) -> int:
        return sum(s.length for s in self.path)


# --------------------------------------------------------------------------------------
# Branches
# --------------------------------------------------------------------------------------
class Branch:
    _ids = itertools.count()

    def __init__(self, session: "Session", path: Sequence[Segment], logits: Optional[mx.array]):
        self.session = session
        self.path: List[Segment] = list(path)
        self.tail = Tail(session.n_layers)
        self.logits = logits  # (vocab,) logits for the next token, or None if nothing fed yet
        self.id = next(Branch._ids)
        self.parent_id: Optional[int] = None
        self.tokens: List[int] = []  # tokens this branch added since its creation
        self.alive = True

    # ---- state
    @property
    def position(self) -> int:
        return sum(s.length for s in self.path) + self.tail.length

    def _freeze_tail(self):
        seg = self.tail.freeze()
        if seg is not None:
            self.path.append(seg)
            self.tail = Tail(self.session.n_layers)

    def snapshot(self) -> Snapshot:
        """Capture this branch's state in O(layers); nothing is copied."""
        self._check()
        self._freeze_tail()
        return Snapshot(tuple(self.path), self.logits)

    def rollback(self, snap: Snapshot):
        """Return this branch to a snapshot (its own, or any other branch's)."""
        self._check()
        self.path = list(snap.path)
        self.tail = Tail(self.session.n_layers)
        self.logits = snap.logits

    def fork(self, n: int = 1) -> List["Branch"]:
        """Create n children that share everything this branch has seen. O(layers), no copies."""
        self._check()
        self._freeze_tail()
        kids = [Branch(self.session, self.path, self.logits) for _ in range(n)]
        for k in kids:
            k.parent_id = self.id
        return kids

    def free(self):
        """Drop this branch's references; shared segments live on while other branches use them."""
        self.path, self.tail, self.logits, self.alive = [], None, None, False

    def feed(self, tokens: Sequence[int], chunk: int = 2048):
        """Append tokens to this branch (prefill). Sets the logits for the next token."""
        self._check()
        toks = list(tokens)
        for i in range(0, len(toks), chunk):
            logits = self.session._forward([self], mx.array(toks[i : i + chunk])[None])
            self.logits = logits[0, -1]
        mx.eval(self.logits)
        self.tokens.extend(toks)

    def _check(self):
        if not self.alive:
            raise RuntimeError(f"branch {self.id} was freed")


# --------------------------------------------------------------------------------------
# Per-forward-pass view handed to the model as its per-layer "cache"
# --------------------------------------------------------------------------------------
class _LayerView:
    def __init__(self, batch: "_Batch", layer: int):
        self.batch = batch
        self.layer = layer

    @property
    def offset(self):
        return self.batch.offset

    def make_mask(self, *args, **kwargs):
        return None  # masking is done in attend()

    def update_and_fetch(self, keys, values):
        b = self.batch
        for i, br in enumerate(b.branches):
            br.tail.append(self.layer, keys[i : i + 1], values[i : i + 1])
        if self.layer == b.n_layers - 1:
            pass  # lengths are committed after the forward pass
        return keys, values  # ignored by attend()

    def attend(self, queries, scale):
        return self.batch.attend(self.layer, queries, scale)


class _Batch:
    def __init__(self, branches: List[Branch], L: int, n_layers: int):
        self.branches = branches
        self.L = L
        self.n_layers = n_layers
        pos = [br.position for br in branches]
        self.start = pos  # position of the first new token, per branch
        self.offset = pos[0] if len(set(pos)) == 1 else mx.array(pos)
        # unique shared segments -> rows that see them
        rows = {}
        for i, br in enumerate(branches):
            for seg in br.path:
                rows.setdefault(seg.id, (seg, []))[1].append(i)
        self.segments = list(rows.values())

    def attend(self, layer, queries, scale):
        B, H, L, D = queries.shape
        if B == 1 and L > 1:
            # Prefill one branch: use the fused kernel over its full key set (segments + tail).
            # The partial-attention path would materialize an (L x context) score matrix.
            br = self.branches[0]
            tk, tv = br.tail.view(layer, br.tail.length + L)
            if br.path:
                tk = mx.concatenate([s.keys[layer] for s in br.path] + [tk], axis=2)
                tv = mx.concatenate([s.values[layer] for s in br.path] + [tv], axis=2)
            return mx.fast.scaled_dot_product_attention(queries, tk, tv, scale=scale, mask="causal")
        parts = [[] for _ in range(B)]  # per branch: list of (o, lse)
        for seg, idx in self.segments:
            k, v = seg.keys[layer], seg.values[layer]
            q = queries if len(idx) == B else queries[mx.array(idx)]
            o, lse = _shared_attention(q, k, v, scale)
            for j, i in enumerate(idx):
                parts[i].append((o[j], lse[j]))
        for i, br in enumerate(self.branches):
            T = br.tail.length + L
            tk, tv = br.tail.view(layer, T)
            mask = None
            if L > 1:
                qpos = mx.arange(T - L, T)[:, None]
                mask = mx.arange(T)[None] <= qpos
            o, lse = _attention(queries[i : i + 1], tk, tv, scale, mask)
            parts[i].append((o[0], lse[0]))
        outs = [_merge(p) for p in parts]
        return mx.stack(outs).astype(queries.dtype)


# --------------------------------------------------------------------------------------
# Attention pieces
# --------------------------------------------------------------------------------------
def _attention(q, k, v, scale, mask=None):
    """q: (B, H, L, D); k, v: (B or 1, Hkv, T, D). Returns f32 o (B, H, L, D), lse (B, H, L, 1)."""
    B, H, L, D = q.shape
    Hkv = k.shape[1]
    rep = H // Hkv
    qg = q.reshape(B, Hkv, rep * L, D)
    s = (qg @ k.transpose(0, 1, 3, 2)).astype(mx.float32) * scale  # (B, Hkv, rep*L, T)
    if mask is not None:
        m = mx.broadcast_to(mask[None, None, None], (1, 1, rep) + mask.shape).reshape(1, 1, rep * L, -1)
        s = mx.where(m, s, mx.array(-mx.inf, mx.float32))
    lse = mx.logsumexp(s, axis=-1, keepdims=True)
    o = (mx.exp(s - lse).astype(v.dtype) @ v).astype(mx.float32)
    return o.reshape(B, H, L, D), lse.reshape(B, H, L, 1)


def _shared_attention(q, k, v, scale):
    """All rows of q attend to one batch-1 segment: fold branches into rows so K/V is read once."""
    B, H, L, D = q.shape
    Hkv = k.shape[1]
    rep = H // Hkv
    qf = q.reshape(B, Hkv, rep, L, D).transpose(1, 2, 0, 3, 4).reshape(1, Hkv, rep * B * L, D)
    s = (qf @ k.transpose(0, 1, 3, 2)).astype(mx.float32) * scale
    lse = mx.logsumexp(s, axis=-1, keepdims=True)
    o = (mx.exp(s - lse).astype(v.dtype) @ v).astype(mx.float32)
    o = o.reshape(Hkv, rep, B, L, D).transpose(2, 0, 1, 3, 4).reshape(B, H, L, D)
    lse = lse.reshape(Hkv, rep, B, L, 1).transpose(2, 0, 1, 3, 4).reshape(B, H, L, 1)
    return o, lse


def _merge(parts):
    if len(parts) == 1:
        return parts[0][0]
    lses = mx.stack([l for _, l in parts])
    total = mx.logsumexp(lses, axis=0)
    return sum(o * mx.exp(l - total) for o, l in parts)


# --------------------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------------------
def greedy(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1)


def make_sampler(temperature: float = 0.0) -> Callable[[mx.array], mx.array]:
    if temperature <= 0:
        return greedy
    return lambda logits: mx.random.categorical(logits * (1.0 / temperature))


class Session:
    def __init__(self, model, tokenizer=None):
        mtype = getattr(getattr(model, "args", None), "model_type", None)
        if mtype not in SUPPORTED_MODEL_TYPES:
            raise NotImplementedError(
                f"model_type {mtype!r} is not supported yet (hybrid, sliding-window and "
                f"recurrent layers need state snapshots). Supported: {sorted(SUPPORTED_MODEL_TYPES)}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.n_layers = len(model.layers)
        self._patch(model)

    def _patch(self, model):
        mod = sys.modules[type(model).__module__]
        orig = mod.scaled_dot_product_attention
        if getattr(orig, "_kvbranch", False):
            return

        def sdpa(queries, keys, values, cache, scale, mask, **kw):
            if isinstance(cache, _LayerView):
                return cache.attend(queries, scale)
            return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, **kw)

        sdpa._kvbranch = True
        mod.scaled_dot_product_attention = sdpa

    def new_branch(self, snapshot: Optional[Snapshot] = None) -> Branch:
        """An empty branch, or one starting from `snapshot` (from snapshot() or load())."""
        br = Branch(self, [], None)
        if snapshot is not None:
            br.rollback(snapshot)
        return br

    # ---- persistence
    def _fingerprint(self) -> str:
        from mlx.utils import tree_flatten

        leaves = tree_flatten(self.model.parameters())
        name, first = leaves[0]
        checksum = mx.sum(first.reshape(-1)[:4096].astype(mx.float32)).item()
        return f"{getattr(self.model.args, 'model_type', '?')}|{len(leaves)}|{name}|{first.shape}|{checksum!r}"

    def save(self, snapshot: Snapshot, path: str):
        """Write a snapshot (its whole history, merged into one segment) to a .safetensors file."""
        if not snapshot.path:
            raise ValueError("snapshot is empty")
        arrays = {}
        for layer in range(self.n_layers):
            arrays[f"k.{layer}"] = mx.concatenate([seg.keys[layer] for seg in snapshot.path], axis=2)
            arrays[f"v.{layer}"] = mx.concatenate([seg.values[layer] for seg in snapshot.path], axis=2)
        if snapshot.logits is not None:
            arrays["logits"] = snapshot.logits
        meta = {"format": "kvbranch-snapshot-1", "model": self._fingerprint(), "position": str(snapshot.position)}
        mx.save_safetensors(path, arrays, metadata=meta)

    def load(self, path: str) -> Snapshot:
        """Read a snapshot written by save(). Raises ValueError if it came from a different model."""
        arrays, meta = mx.load(path, return_metadata=True)
        if meta.get("format") != "kvbranch-snapshot-1":
            raise ValueError(f"{path} is not a kvbranch snapshot")
        if meta.get("model") != self._fingerprint():
            raise ValueError(f"{path} was saved from a different model")
        seg = Segment([arrays[f"k.{i}"] for i in range(self.n_layers)],
                      [arrays[f"v.{i}"] for i in range(self.n_layers)])
        return Snapshot((seg,), arrays.get("logits"))

    def _forward(self, branches: List[Branch], tokens: mx.array) -> mx.array:
        L = tokens.shape[1]
        batch = _Batch(branches, L, self.n_layers)
        views = [_LayerView(batch, i) for i in range(self.n_layers)]
        logits = self.model(tokens, cache=views)
        for br in branches:
            br.tail.length += L
        return logits

    def step(self, branches: List[Branch], tokens: Sequence[int]):
        """Append one token to each branch in a single batched forward pass; updates each branch's logits."""
        if len(branches) != len(tokens):
            raise ValueError("need exactly one token per branch")
        for br in branches:
            br._check()
        logits = self._forward(list(branches), mx.array(list(tokens))[:, None])
        for i, (br, t) in enumerate(zip(branches, tokens)):
            br.logits = logits[i, -1]
            br.tokens.append(int(t))
        mx.eval([br.logits for br in branches])

    def generate(
        self,
        branches: List[Branch],
        max_tokens: int,
        sampler: Optional[Callable] = None,
        stop_tokens: Optional[set] = None,
    ) -> List[List[int]]:
        """Decode all branches together, one token each per step. Every branch must have been fed."""
        sampler = sampler or greedy
        if stop_tokens is None and self.tokenizer is not None:
            stop_tokens = set(getattr(self.tokenizer, "eos_token_ids", []) or [])
        stop_tokens = stop_tokens or set()
        active = list(branches)
        out = {br.id: [] for br in branches}
        for br in branches:
            br._check()
            if br.logits is None:
                raise ValueError(f"branch {br.id} has no logits yet: feed() it first")
        for _ in range(max_tokens):
            if not active:
                break
            nxt = sampler(mx.stack([br.logits for br in active]))
            mx.eval(nxt)
            toks = nxt.tolist()
            self.step(active, toks)
            for br, t in zip(active, toks):
                out[br.id].append(t)
            active = [br for br, t in zip(active, toks) if t not in stop_tokens]
        return [out[br.id] for br in branches]

    def memory(self, branches: Sequence[Branch]) -> dict:
        """Bytes held by the given branches: unique shared segments counted once, plus tails."""
        segs = {}
        for br in branches:
            for s in br.path:
                segs[s.id] = s
        shared = sum(s.nbytes for s in segs.values())
        tails = sum(br.tail.nbytes for br in branches if br.alive)
        naive = sum(
            sum(s.nbytes for s in br.path) + br.tail.nbytes for br in branches if br.alive
        )
        return {"segments": len(segs), "shared_bytes": shared, "tail_bytes": tails,
                "total_bytes": shared + tails, "naive_copy_bytes": naive}
