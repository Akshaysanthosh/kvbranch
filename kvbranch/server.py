"""OpenAI-compatible HTTP server on top of kvbranch.

    python -m kvbranch.server --model mlx-community/Qwen3-8B-4bit --port 8080

What branching adds to a plain server:
- `n` > 1 prefills the prompt once and decodes the n completions as one batch from forks.
- Prefix cache: after each request the prompt and the finished conversation are kept as snapshots.
  A later request forks from the longest prefix it shares with any of them and prefills only the
  rest (multi-turn chat, agents sharing a long system prompt or document).

Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions (both with "stream").
Uses only the standard library. Requests are served one at a time.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator, List, Optional, Sequence, Tuple

import mlx.core as mx

from .core import Branch, Session, Snapshot


def _sampler(temperature: float, top_p: float):
    from mlx_lm.sample_utils import make_sampler

    s = make_sampler(temp=temperature, top_p=top_p if 0 < top_p < 1 else 0.0)
    # mlx-lm samplers expect log-probabilities (top-p ranks by them); branches hold raw logits.
    return lambda logits: s(logits - mx.logsumexp(logits, axis=-1, keepdims=True))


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


class Engine:
    """Token-level generation with fork-based n and the prefix cache. No HTTP in here."""

    def __init__(self, session: Session, cache_bytes: int = 4 << 30):
        self.session = session
        self.cache = PrefixCache(cache_bytes)
        self.lock = threading.Lock()

    def _start(self, prompt: Sequence[int], save_at: Sequence[int] = ()) -> Tuple[Branch, int]:
        snap, hit = self.cache.lookup(prompt)
        br = self.session.new_branch(snap)
        rest = list(prompt[hit:])
        if rest:
            pos = hit
            if self.session.state_sizes:  # recurrent state can't be cut later, so save it on the way
                for p in sorted(set(save_at)):
                    if pos < p < len(prompt) and p >= self.cache.min_match:
                        br.feed(prompt[pos:p])
                        self.cache.add(prompt[:p], br.snapshot())
                        pos = p
            br.feed(prompt[pos:])
        elif br.logits is None:
            raise ValueError("empty prompt")
        self.cache.add(prompt, br.snapshot())
        return br, hit

    def stream(self, prompt: Sequence[int], n: int = 1, max_tokens: int = 256, temperature: float = 0.0,
               top_p: float = 1.0, stop_tokens: Optional[set] = None, seed: Optional[int] = None,
               save_at: Sequence[int] = ()) -> Iterator[Tuple[int, int, Optional[str]]]:
        """Yield (choice index, token, finish_reason or None). finish_reason is set on a choice's last token.
        `save_at`: prompt positions worth a snapshot of their own (used for hybrid models only)."""
        if seed is not None:
            mx.random.seed(seed)
        sample = _sampler(temperature, top_p)
        stop_tokens = stop_tokens or set()
        with self.lock:
            root, self.last_cache_hit = self._start(prompt, save_at)
            branches = root.fork(n) if n > 1 else [root]
            active = list(range(n))
            gen = [[] for _ in range(n)]
            try:
                for step in range(max_tokens):
                    if not active:
                        break
                    toks = sample(mx.stack([branches[i].logits for i in active])).tolist()
                    last = step == max_tokens - 1
                    still = []
                    for i, t in zip(active, toks):
                        gen[i].append(t)
                        reason = "stop" if t in stop_tokens else ("length" if last else None)
                        yield i, t, reason
                        if reason is None:
                            still.append(i)
                    if still and not last:
                        self.session.step([branches[i] for i in still], [gen[i][-1] for i in still])
                    active = still
                # Keep each finished conversation for the next turn. A choice's last token (stop token or
                # the one that hit max_tokens) was never fed, so the branch holds prompt + gen[:-1].
                for i, br in enumerate(branches):
                    if len(gen[i]) > 1:
                        self.cache.add(list(prompt) + gen[i][:-1], br.snapshot())
            finally:
                for br in branches:
                    br.free()
                if n > 1:
                    root.free()


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    server_version = "kvbranch"
    app: "App"

    def log_message(self, fmt, *args):
        if self.app.verbose:
            super().log_message(fmt, *args)

    def _json(self, code: int, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": self.app.model_id, "object": "model", "owned_by": "local"}]})
        self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        route = self.path.rstrip("/")
        if route not in ("/v1/chat/completions", "/v1/completions"):
            return self._json(404, {"error": {"message": f"no route {self.path}"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self.app.handle(self, route.endswith("chat/completions"), req)
        except (ValueError, KeyError, TypeError) as e:
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})


class App:
    def __init__(self, engine: Engine, tokenizer, model_id: str, verbose: bool = False):
        self.engine, self.tok, self.model_id, self.verbose = engine, tokenizer, model_id, verbose
        self.eos = set(getattr(tokenizer, "eos_token_ids", []) or [])

    def prompt_tokens(self, chat: bool, req, add_generation_prompt: bool = True) -> List[int]:
        if chat:
            msgs = req["messages"]
            kw = {"enable_thinking": req["enable_thinking"]} if "enable_thinking" in req else {}
            return list(self.tok.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt, tokenize=True,
                                                     **kw))
        p = req["prompt"]
        return list(p) if isinstance(p, list) else self.tok.encode(p)

    def save_points(self, prompt: List[int], req) -> List[int]:
        """Where later chat prompts are likely to diverge from this one: after the system prompt, and
        before the assistant header (templates may rewrite what follows it on the next turn)."""
        msgs = req["messages"]
        system = []
        for m in msgs:
            if m.get("role") not in ("system", "developer"):
                break
            system.append(m)
        render = lambda m, gen: self.prompt_tokens(True, {**req, "messages": m}, gen)
        points = []
        try:
            if system:
                a, b = (render(system + [{"role": "user", "content": c}], True) for c in ("a", "b"))
                points.append(_common_prefix(a[: _common_prefix(a, b)], prompt))
            points.append(_common_prefix(render(msgs, False), prompt))
        except Exception:  # a template may reject these message lists; caching is best effort
            pass
        return points

    def handle(self, h: _Handler, chat: bool, req):
        prompt = self.prompt_tokens(chat, req)
        n = int(req.get("n", 1))
        if not 1 <= n <= 64:
            raise ValueError("n must be between 1 and 64")
        stops = [req["stop"]] if isinstance(req.get("stop"), str) else list(req.get("stop") or [])
        kw = dict(n=n, max_tokens=int(req.get("max_tokens") or req.get("max_completion_tokens") or 256),
                  temperature=float(req.get("temperature", 1.0 if n > 1 else 0.0)), top_p=float(req.get("top_p", 1.0)),
                  stop_tokens=self.eos, seed=req.get("seed"))
        if chat and self.engine.session.state_sizes:
            kw["save_at"] = self.save_points(prompt, req)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        t0 = time.perf_counter()
        events = self.engine.stream(prompt, **kw)
        if req.get("stream"):
            return self._stream(h, chat, rid, created, obj, n, events, stops)

        toks = [[] for _ in range(n)]
        reasons = ["length"] * n
        for i, t, r in events:
            if r != "stop":
                toks[i].append(t)
            if r:
                reasons[i] = r
        choices = []
        for i in range(n):
            text, hit = _apply_stops(self.tok.decode(toks[i]), stops)
            reason = "stop" if hit else reasons[i]
            choices.append({"index": i, "finish_reason": reason,
                            **({"message": {"role": "assistant", "content": text}} if chat else {"text": text})})
        completion = sum(map(len, toks))
        h._json(200, {"id": rid, "object": obj, "created": created, "model": self.model_id, "choices": choices,
                      "usage": {"prompt_tokens": len(prompt), "completion_tokens": completion,
                                "total_tokens": len(prompt) + completion},
                      "kvbranch": {"cached_prompt_tokens": self.engine.last_cache_hit,
                                   "seconds": round(time.perf_counter() - t0, 3)}})

    def _stream(self, h, chat, rid, created, obj, n, events, stops):
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        h.end_headers()
        toks = [[] for _ in range(n)]
        sent = [""] * n
        done = [False] * n

        def emit(i, delta, reason):
            payload = {"index": i, "finish_reason": reason}
            payload.update({"delta": {"content": delta} if delta or not reason else {}} if chat else {"text": delta})
            chunk = {"id": rid, "object": obj + ".chunk" if chat else obj, "created": created,
                     "model": self.model_id, "choices": [payload]}
            h.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            h.wfile.flush()

        for i, t, r in events:
            if done[i]:
                continue
            if r != "stop":
                toks[i].append(t)
            text, hit = _apply_stops(self.tok.decode(toks[i]), stops)
            if text.endswith("�") and not (r or hit):
                continue  # incomplete UTF-8 sequence: wait for the next token
            delta = text[len(sent[i]):]
            sent[i] = text
            reason = "stop" if hit else r
            emit(i, delta, reason)
            done[i] = reason is not None
        h.wfile.write(b"data: [DONE]\n\n")
        h.wfile.flush()


def _apply_stops(text: str, stops: List[str]) -> Tuple[str, bool]:
    cut = min((text.find(s) for s in stops if s and s in text), default=-1)
    return (text[:cut], True) if cut >= 0 else (text, False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cache-gb", type=float, default=4.0, help="prefix-cache budget for KV snapshots")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    from mlx_lm import load

    model, tok = load(args.model)
    engine = Engine(Session(model, tok), cache_bytes=int(args.cache_gb * (1 << 30)))
    _Handler.app = App(engine, tok, args.model, args.verbose)
    srv = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"kvbranch server: http://{args.host}:{args.port}/v1  (model {args.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
