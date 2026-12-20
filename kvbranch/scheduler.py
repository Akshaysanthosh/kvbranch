"""Serves many generation requests from one model: prefix cache, fork-based n, and a shared decode batch.

One thread owns the model. Each turn of its loop reads at most one chunk of one waiting prompt, then
decodes one token for every running choice in a single batched step, whatever their lengths. Requests
that arrive together and share a prefix are read one after another, so the later ones find the
earlier one's prefix in the cache. No HTTP in here.
"""

from __future__ import annotations

import queue
import random
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import mlx.core as mx

from .core import Branch, Session, Snapshot

PREFILL_CHUNK = 2048       # when nothing is decoding
PREFILL_CHUNK_BUSY = 512   # when other requests are waiting for their next token


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    if tuple(a[:n]) == tuple(b[:n]):
        return n
    return next(i for i in range(n) if a[i] != b[i])


class PrefixCache:
    """Snapshots keyed by the token sequence they hold, evicted least-recently-used over a byte budget.

    A lookup reuses the longest prefix shared with *any* entry. If the shared part ends inside a
    segment, the segment is split in place for every entry that holds it, so all later requests fork
    from the same shared piece. Recurrent state can't be cut, so entries of hybrid models are only
    reused whole; the server saves extra snapshots at useful points for them.
    """

    def __init__(self, max_bytes: int, min_match: int = 128):
        self.max_bytes = max_bytes
        self.min_match = min_match  # shorter partial matches aren't worth an extra segment per decode step
        self.items: "OrderedDict[Tuple[int, ...], Snapshot]" = OrderedDict()

    def lookup(self, tokens: Sequence[int]) -> Tuple[Optional[Snapshot], int]:
        """(snapshot, length) for the longest reusable prefix of `tokens`. Unless the snapshot covers all
        of `tokens` and has logits, at least one token is left to feed."""
        tokens = tuple(tokens)
        best, n, whole = None, 0, False
        for key, snap in self.items.items():
            c = _common_prefix(key, tokens)
            if c == len(key) and (c < len(tokens) or snap.logits is not None):
                if c > n or (c == n and not whole):
                    best, n, whole = key, c, True
                continue
            c = min(c, len(tokens) - 1)
            if c > n and c >= self.min_match and not any(st is not None for st in snap.state or ()):
                best, n, whole = key, c, False
        if best is None:
            return None, 0
        self.items.move_to_end(best)
        return (self.items[best] if whole else self._cut(best, n)), n

    def _cut(self, key: Tuple[int, ...], n: int) -> Snapshot:
        end = 0
        for i, seg in enumerate(self.items[key].path):
            if end + seg.length > n:
                if n > end:
                    self._replace({seg.id: seg.split(n - end)})
                    i += 1
                break
            end += seg.length
        return Snapshot(self.items[key].path[:i], None)

    def _replace(self, new: dict):
        """Swap segments (by id) for equivalent ones in every entry."""
        for key, snap in self.items.items():
            if any(seg.id in new for seg in snap.path):
                path = tuple(p for seg in snap.path for p in new.get(seg.id, (seg,)))
                self.items[key] = Snapshot(path, snap.logits, snap.state)

    def add(self, tokens: Sequence[int], snap: Snapshot):
        key = tuple(tokens)
        if key:
            self.items[key] = snap
            self.items.move_to_end(key)
            self._evict()

    def _segments(self) -> dict:
        return {seg.id: seg for snap in self.items.values() for seg in snap.path}

    def nbytes(self) -> int:
        """Memory the entries keep alive: each underlying buffer once, at its full size."""
        return sum({seg.buffer_id: seg.buffer_bytes for seg in self._segments().values()}.values())

    def _evict(self):
        while len(self.items) > 1 and self.nbytes() > self.max_bytes:
            self.items.popitem(last=False)
            self._release_buffers()

    def _release_buffers(self):
        """Copy out pieces that keep a mostly unused buffer alive after the rest of it was evicted."""
        held = {}
        for seg in self._segments().values():
            held.setdefault(seg.buffer_id, []).append(seg)
        self._replace({seg.id: (seg.detach(),) for segs in held.values()
                       if 2 * sum(s.nbytes for s in segs) < segs[0].buffer_bytes for seg in segs})


@dataclass
class Request:
    """One prompt with n choices. Read `events`: (choice, token, finish_reason or None) per token, an
    Exception if the request failed, then None. A choice's last token carries its finish reason."""

    prompt: List[int]
    n: int = 1
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    stop_tokens: set = field(default_factory=set)
    seed: Optional[int] = None
    save_at: Sequence[int] = ()  # prompt positions worth a snapshot of their own (hybrid models only)
    events: "queue.SimpleQueue" = field(default_factory=queue.SimpleQueue)
    cached_tokens: int = 0

    def __post_init__(self):
        self.cancelled = False
        self.finished = set()  # choices the reader has ended early (it saw a stop string)
        if self.seed is None:
            self.seed = random.getrandbits(32)

    def cancel(self):
        self.cancelled = True

    def finish(self, choice: int):
        self.finished.add(choice)


@dataclass
class _Choice:
    req: Request
    index: int
    branch: Branch
    tokens: List[int] = field(default_factory=list)

    def __post_init__(self):
        self.key = mx.random.split(mx.random.key(self.req.seed), self.req.n)[self.index]

    def next_key(self) -> mx.array:
        self.key, use = mx.random.split(self.key)
        return use


class Engine:
    def __init__(self, session: Session, cache_bytes: int = 4 << 30, max_branches: int = 16,
                 memory_bytes: Optional[int] = None):
        self.session = session
        self.cache = PrefixCache(cache_bytes)
        self.max_branches = max_branches
        self.memory_bytes = memory_bytes  # for all K/V: running requests and the cache. None: no limit
        self.inbox: "queue.SimpleQueue[Request]" = queue.SimpleQueue()
        self.waiting: "deque[Request]" = deque()
        self.reading: Optional[Tuple[Request, Branch]] = None
        self.running: List[_Choice] = []
        self.last_cache_hit = 0
        self._token_bytes: Optional[float] = None
        self._thread: Optional[threading.Thread] = None

    # ---- called from any thread
    def submit(self, req: Request) -> Request:
        if not req.prompt:
            raise ValueError("empty prompt")
        if not 1 <= req.n <= self.max_branches:
            raise ValueError(f"n must be between 1 and {self.max_branches}")
        if req.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.inbox.put(req)
        return req

    def start(self):
        """Run the loop on its own thread. Nothing else may use the model after this."""
        self._thread = threading.Thread(target=self._loop, name="kvbranch", daemon=True)
        self._thread.start()

    def stream(self, prompt: Sequence[int], **kw) -> Iterator[Tuple[int, int, Optional[str]]]:
        """Submit one request and yield its events. Without start(), the loop runs inside this call."""
        req = self.submit(Request(list(prompt), **kw))
        try:
            while True:
                if self._thread is None:
                    while req.events.empty():
                        self.turn()
                ev = req.events.get()
                if ev is None:
                    return
                if isinstance(ev, Exception):
                    raise ev
                yield ev
        finally:
            req.cancel()
            if self._thread is None:
                self._drop_cancelled()

    # ---- the loop
    def _loop(self):
        while True:
            if not (self.waiting or self.reading or self.running):
                self.waiting.append(self.inbox.get())
            try:
                self.turn()
            except Exception as e:  # a bug here must not leave clients waiting forever
                reqs = {id(r): r for r in [*self.waiting, *(c.req for c in self.running)]}
                if self.reading:
                    reqs[id(self.reading[0])] = self.reading[0]
                for r in reqs.values():
                    self._fail(r, e)
                self._drop_cancelled()

    def turn(self):
        """Admit, read one prompt chunk, decode one token per running choice."""
        while not self.inbox.empty():
            self.waiting.append(self.inbox.get())
        self._drop_cancelled()
        if self.reading is None and self.waiting:
            self._admit()
        if self.reading is not None:
            req, br = self.reading
            try:
                self._read(req, br)
            except Exception as e:
                self.reading = None
                br.free()
                self._fail(req, e)
        if self.running:
            self._decode()

    @staticmethod
    def _fail(req: Request, e: Exception):
        req.cancel()
        req.events.put(e)
        req.events.put(None)

    def _drop_cancelled(self):
        self.waiting = deque(r for r in self.waiting if not r.cancelled)
        if self.reading and self.reading[0].cancelled:
            self.reading[1].free()
            self.reading = None
        for c in self.running:
            if c.req.cancelled:
                c.branch.free()
            elif c.index in c.req.finished:
                self._end(c)
        self.running = [c for c in self.running if c.branch.alive]

    def _admit(self):
        req = self.waiting[0]
        if self.running and len(self.running) + req.n > self.max_branches:
            return
        snap, hit = self.cache.lookup(req.prompt)
        fits = self._make_room(req, hit, snap)
        if not fits and not self.running and snap is not None:
            # Even a short shared piece keeps the whole buffer it was cut from. Do without it.
            snap, hit = None, 0
            fits = self._make_room(req, hit, snap)
        if not fits:
            if not self.running:
                self.waiting.popleft()
                self._fail(req, MemoryError(f"a prompt of {len(req.prompt):,} tokens with {req.n} completion(s) "
                                            "doesn't fit in memory"))
            return
        self.waiting.popleft()
        req.cached_tokens = self.last_cache_hit = hit
        self.reading = req, self.session.new_branch(snap)

    def _make_room(self, req: Request, hit: int, snap: Optional[Snapshot]) -> bool:
        if self.memory_bytes is None:
            return True
        if self._token_bytes is None:  # measure it: one token through the model
            probe = self.session.new_branch()
            probe.feed(req.prompt[:1])
            self._token_bytes = probe.snapshot().path[0].nbytes
            probe.free()
        # Clients often ask for far more tokens than they use, so count at most 1K per choice up front.
        new = (len(req.prompt) - hit) + req.n * min(req.max_tokens, 1024)
        owed = sum(max(0, min(c.req.max_tokens, 1024) - len(c.tokens)) for c in self.running)
        need = (new + owed) * self._token_bytes
        pinned = list(snap.path) if snap else []
        if self._held(pinned, cache=False) + need > self.memory_bytes:
            return False  # emptying the cache wouldn't be enough, so keep it
        while self.cache.items and self._held(pinned) + need > self.memory_bytes:
            self.cache.items.popitem(last=False)
            self.cache._release_buffers()
        return True

    def _held(self, extra: Sequence = (), cache: bool = True) -> int:
        branches = [c.branch for c in self.running]
        segs = [s for br in branches for s in br.path] + list(extra)
        if cache:
            segs += self.cache._segments().values()
        return sum({s.buffer_id: s.buffer_bytes for s in segs}.values()) + sum(br.tail.nbytes for br in branches)

    def _read(self, req: Request, br: Branch):
        pos, total = br.position, len(req.prompt)
        if pos < total:
            end = min(total, pos + (PREFILL_CHUNK_BUSY if self.running else PREFILL_CHUNK))
            if self.session.state_sizes:  # recurrent state can't be cut later, so save it on the way
                points = [p for p in req.save_at if pos < p < end and p >= self.cache.min_match]
                end = min([end] + points)
            br.feed(req.prompt[pos:end])
            if end < total:
                if end in req.save_at:
                    self.cache.add(req.prompt[:end], br.snapshot())
                return
        self.reading = None
        self.cache.add(req.prompt, br.snapshot())
        branches = br.fork(req.n) if req.n > 1 else [br]
        if req.n > 1:
            br.free()
        self.running += [_Choice(req, i, b) for i, b in enumerate(branches)]

    def _sample(self) -> List[int]:
        """One token per running choice, each request with its own settings and random numbers."""
        from mlx_lm.sample_utils import apply_top_p

        rows = {}
        for i, c in enumerate(self.running):
            rows.setdefault(id(c.req), []).append(i)
        picks, order = [], []
        greedy = [i for idx in rows.values() for i in idx if self.running[i].req.temperature <= 0]
        if greedy:
            picks.append(mx.argmax(mx.stack([self.running[i].branch.logits for i in greedy]), axis=-1))
            order += greedy
        for idx in rows.values():
            req = self.running[idx[0]].req
            if req.temperature <= 0:
                continue
            logits = mx.stack([self.running[i].branch.logits for i in idx])
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if 0 < req.top_p < 1:
                logp = apply_top_p(logp, req.top_p)
            # One key per choice and position, so a choice's draws don't depend on what else is running.
            for j, i in enumerate(idx):
                c = self.running[i]
                picks.append(mx.random.categorical(logp[j : j + 1] * (1 / req.temperature), key=c.next_key()))
                order.append(i)
        toks = mx.concatenate([p.astype(mx.uint32) for p in picks]).tolist()
        out = [0] * len(order)
        for i, t in zip(order, toks):
            out[i] = t
        return out

    def _decode(self):
        going = []
        for c, t in zip(self.running, self._sample()):
            c.tokens.append(t)
            reason = "stop" if t in c.req.stop_tokens else "length" if len(c.tokens) >= c.req.max_tokens else None
            c.req.events.put((c.index, t, reason))
            if reason:
                self._end(c)
            else:
                going.append(c)
        self.running = going
        if not going:
            return
        try:
            self.session.step([c.branch for c in going], [c.tokens[-1] for c in going])
        except Exception:  # find out which request it was; nothing is committed by a failed step
            for c in going:
                try:
                    self.session.step([c.branch], [c.tokens[-1]])
                except Exception as e:
                    if not c.req.cancelled:
                        self._fail(c.req, e)
            self._drop_cancelled()

    def _end(self, c: _Choice):
        """A choice is done: keep its conversation for the next turn. Its last token was never fed."""
        fed = c.branch.position - len(c.req.prompt)
        if fed > 0:
            self.cache.add(c.req.prompt + c.tokens[:fed], c.branch.snapshot())
        c.branch.free()
        if not any(o.branch.alive for o in self.running if o.req is c.req):
            c.req.events.put(None)
