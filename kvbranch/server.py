"""OpenAI-compatible HTTP server on top of kvbranch.

    python -m kvbranch.server --model mlx-community/Qwen3-8B-4bit --port 8080

What branching adds to a plain server:
- Requests decode together. Ones that share a long prefix (agents with the same system prompt and
  tools, n > 1, follow-up turns) store it once and read it once per token.
- Prefix cache: after each request the prompt and the finished conversation are kept as snapshots.
  A later request forks from the longest prefix it shares with any of them and prefills only the
  rest.

Endpoints: GET /v1/models, POST /v1/chat/completions (with tools), POST /v1/completions, both with
"stream". Uses only the standard library.
"""

from __future__ import annotations

import argparse
import copy
import json
import queue
import select
import socket
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator, List, Optional, Sequence, Tuple

import mlx.core as mx

from .core import Session
from .scheduler import Engine, PrefixCache, Request, _common_prefix  # noqa: F401 (Engine: public name)

KEEPALIVE_S = 10


# --------------------------------------------------------------------------------------
# Text out of tokens
# --------------------------------------------------------------------------------------
class Detokenizer:
    """Text piece by piece, decoding only a short window, never half a character."""

    def __init__(self, tok):
        self.tok, self.toks, self.start, self.read = tok, [], 0, 0

    def add(self, token: int) -> str:
        self.toks.append(token)
        return self._take()

    def _take(self, final: bool = False) -> str:
        old = self.tok.decode(self.toks[self.start : self.read]) if self.read > self.start else ""
        new = self.tok.decode(self.toks[self.start :]) if len(self.toks) > self.start else ""
        if len(new) <= len(old) or (new.endswith("\ufffd") and not final):
            return ""
        self.start, self.read = self.read, len(self.toks)
        return new[len(old) :]

    def finish(self) -> str:
        return self._take(final=True)


class ReplyParser:
    """Splits a reply, as it is written, into ("reasoning" | "content", text) and ("tool", raw call).

    Text that might be the start of a marker or stop string is held back until it is clear.
    After a stop string, `stopped` is True and the rest is ignored."""

    def __init__(self, think: Tuple[Optional[str], Optional[str]] = (None, None),
                 tool: Tuple[Optional[str], Optional[str]] = (None, None), stops: Sequence[str] = (),
                 thinking: bool = False):
        self.think, self.tool, self.stops = think, tool, [s for s in stops if s]
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.trim = thinking  # at the start of a section: drop the newlines after its marker
        self.stopped = False

    def _markers(self) -> List[str]:
        if self.mode == "reasoning":
            return [self.think[1]]
        if self.mode == "tool":
            return [self.tool[1]] if self.tool[1] else []
        return [m for m in (self.think[0], self.tool[0]) if m] + self.stops

    def feed(self, text: str, final: bool = False) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self.buf += text
        while not self.stopped:
            marks = self._markers()
            hits = [(self.buf.find(m), -len(m), m) for m in marks if m in self.buf]
            if hits:
                at, _, m = min(hits)
                text = self.buf[:at]
                if self.mode == "reasoning" or (self.mode == "content" and m == self.tool[0]):
                    text = text.rstrip()  # blank lines before a marker belong to the format
                self._emit(out, text, closing=True)
                self.buf = self.buf[at + len(m) :]
                self._switch(m)
                continue
            if self.mode == "tool":
                if final:
                    self._emit(out, self.buf, closing=True)
                    self.buf = ""
                break
            keep = 0 if final else max((k for m in marks for k in range(1, len(m)) if self.buf.endswith(m[:k])), default=0)
            cut = len(self.buf) - keep
            if not final and (self.mode == "reasoning" or self.tool[0]):
                cut = len(self.buf[:cut].rstrip())  # dropped if a marker follows
            self._emit(out, self.buf[:cut])
            self.buf = self.buf[cut:]
            break
        return out

    def _switch(self, marker: str):
        if self.mode == "content" and marker in self.stops and marker not in (self.think[0], self.tool[0]):
            self.stopped = True
        elif self.mode == "content":
            self.mode = "reasoning" if marker == self.think[0] else "tool"
        else:
            self.mode = "content"
        self.trim = self.mode != "tool"

    def _emit(self, out, text: str, closing: bool = False):
        if self.mode == "tool":
            if closing:
                out.append(("tool", text))
            return
        if self.trim:
            text = text.lstrip("\n")
            self.trim = not text
        if text:
            out.append((self.mode, text))


class ToolCalls:
    """Raw calls -> OpenAI tool_calls entries, using mlx-lm's parser for the model."""

    def __init__(self, tok, tools):
        self.tok, self.tools, self.count = tok, tools, 0

    def parse(self, raw: str) -> Optional[List[dict]]:
        try:
            calls = self.tok.tool_parser(raw, self.tools)
            calls = calls if isinstance(calls, list) else [calls]
            out = []
            for c in calls:
                args = c.get("arguments", {})
                out.append({"index": self.count + len(out), "id": c.get("id") or "call_" + uuid.uuid4().hex[:24],
                            "type": "function", "function": {"name": str(c["name"]), "arguments": args if isinstance(
                                args, str) else json.dumps(args, ensure_ascii=False)}})
        except Exception:  # parsers raise many things on malformed or cut-off calls
            return None
        self.count += len(out)
        return out


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------
class Disconnected(Exception):
    pass


class _Handler(BaseHTTPRequestHandler):
    server_version = "kvbranch"
    app: "App"
    streaming = False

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

    def _error(self, code: int, message: str, kind: str):
        err = {"error": {"message": message, "type": kind}}
        if self.streaming:  # the 200 has gone out already
            self.send_event(err)
        else:
            self._json(code, err)

    def start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.streaming = True

    def send_event(self, obj):
        self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
        self.wfile.flush()

    def gone(self) -> bool:
        """True if the client has closed the connection."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": self.app.model_id, "object": "model", "owned_by": "local"}]})
        self._json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        route = self.path.rstrip("/")
        if route not in ("/v1/chat/completions", "/v1/completions"):
            return self._json(404, {"error": {"message": f"no route {self.path}"}})
        try:
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                self.app.handle(self, route.endswith("chat/completions"), req)
            except (Disconnected, ConnectionError):
                pass
            except KeyError as e:
                self._error(400, f"missing field {e}", "invalid_request_error")
            except (ValueError, TypeError, MemoryError) as e:
                self._error(400, str(e), "invalid_request_error")
            except Exception as e:
                self._error(500, f"{type(e).__name__}: {e}", "server_error")
        except ConnectionError:
            pass


def _clean_messages(messages) -> List[dict]:
    """OpenAI messages in the shape chat templates expect: text content, arguments as objects, and one
    system message at the start (some templates reject a system + developer pair)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out: List[dict] = []
    for m in copy.deepcopy(messages):
        if m["role"] == "developer":
            m["role"] = "system"
        c = m.get("content")
        if isinstance(c, list):
            if any(p.get("type") != "text" for p in c):
                raise ValueError("only text content is supported")
            c = "".join(p["text"] for p in c)
        m["content"] = c or ""
        for call in m.get("tool_calls") or []:
            f = call["function"]
            if isinstance(f.get("arguments"), str):
                f["arguments"] = json.loads(f["arguments"] or "{}")
        if out and len(out) == 1 and m["role"] == out[0]["role"] == "system":
            out[0]["content"] += "\n\n" + m["content"]
        else:
            out.append(m)
    return out


class App:
    def __init__(self, engine: Engine, tokenizer, model_id: str, verbose: bool = False, max_tokens: int = 2048):
        self.engine, self.tok, self.model_id, self.verbose = engine, tokenizer, model_id, verbose
        self.max_tokens = max_tokens
        self.eos = set(getattr(tokenizer, "eos_token_ids", []) or [])

    def _tools(self, req) -> Optional[list]:
        tools, choice = req.get("tools"), req.get("tool_choice")
        if choice not in (None, "auto", "none"):
            raise ValueError("tool_choice can only be 'auto' or 'none': kvbranch can't force a tool call")
        if not tools or choice == "none":
            return None
        if any(t.get("type") != "function" for t in tools):
            raise ValueError("only tools of type 'function' are supported")
        if getattr(self.tok, "tool_parser", None) is None:
            raise ValueError("this model has no tool-call format that mlx-lm can parse")
        return tools

    def prompt_tokens(self, chat: bool, req, add_generation_prompt: bool = True) -> List[int]:
        if chat:
            kw = dict(req.get("chat_template_kwargs") or {})
            if "enable_thinking" in req:
                kw["enable_thinking"] = req["enable_thinking"]
            if tools := self._tools(req):
                kw["tools"] = tools
            return list(self.tok.apply_chat_template(_clean_messages(req["messages"]), tokenize=True,
                                                     add_generation_prompt=add_generation_prompt, **kw))
        p = req["prompt"]
        return list(p) if isinstance(p, list) else self.tok.encode(p)

    def save_points(self, prompt: List[int], req) -> List[int]:
        """Where later chat prompts are likely to diverge from this one: after the system prompt, and
        before the assistant header (templates may rewrite what follows it on the next turn)."""
        msgs = _clean_messages(req["messages"])
        system = msgs[:1] if msgs[0]["role"] == "system" else []
        render = lambda m, gen: self.prompt_tokens(True, {**req, "messages": m}, gen)
        points = []
        try:
            if system or req.get("tools"):
                a, b = (render(system + [{"role": "user", "content": c}], True) for c in ("a", "b"))
                points.append(_common_prefix(a[: _common_prefix(a, b)], prompt))
            points.append(_common_prefix(render(msgs, False), prompt))
        except Exception:  # a template may reject these message lists; caching is best effort
            pass
        return points

    def _parser(self, chat: bool, req, prompt: List[int], stops) -> ReplyParser:
        if not chat:
            return ReplyParser(stops=stops)
        start, end = getattr(self.tok, "think_start", None), getattr(self.tok, "think_end", None)
        tail = self.tok.decode(prompt[-64:]) if start else ""
        tool = (self.tok.tool_call_start, self.tok.tool_call_end) if self._tools(req) else (None, None)
        return ReplyParser((start, end) if start and end else (None, None), tool, stops,
                           thinking=bool(start and end) and tail.rfind(start) > tail.rfind(end))

    def handle(self, h: _Handler, chat: bool, req):
        if (req.get("response_format") or {}).get("type", "text") != "text":
            raise ValueError("response_format is not supported")
        if req.get("logprobs"):
            raise ValueError("logprobs are not supported")
        prompt = self.prompt_tokens(chat, req)
        n = int(req.get("n") or 1)
        stops = [req["stop"]] if isinstance(req.get("stop"), str) else list(req.get("stop") or [])
        num = lambda name, default: float(default if req.get(name) is None else req[name])
        r = Request(prompt, n=n, max_tokens=int(req.get("max_tokens") or req.get("max_completion_tokens") or self.max_tokens),
                    temperature=num("temperature", 1.0 if n > 1 else 0.0), top_p=num("top_p", 1.0),
                    stop_tokens=self.eos, seed=req.get("seed"))
        if chat and self.engine.session.state_sizes:
            r.save_at = self.save_points(prompt, req)
        t0 = time.perf_counter()
        self.engine.submit(r)
        try:
            (self._stream if req.get("stream") else self._reply)(h, chat, req, r, stops, t0)
        finally:
            r.cancel()

    def _events(self, h: _Handler, r: Request) -> Iterator[Tuple[int, int, Optional[str]]]:
        """Events from the engine, watching for the client going away."""
        last = time.monotonic()
        while True:
            try:
                ev = r.events.get(timeout=0.5)
            except queue.Empty:
                if h.gone():
                    raise Disconnected
                if h.streaming and time.monotonic() - last > KEEPALIVE_S:
                    h.wfile.write(b": working\n\n")  # so clients don't time out during a long prefill
                    h.wfile.flush()
                    last = time.monotonic()
                continue
            if ev is None:
                return
            if isinstance(ev, Exception):
                raise ev
            if not h.streaming and time.monotonic() - last > 0.5:
                last = time.monotonic()
                if h.gone():
                    raise Disconnected
            yield ev

    def _pieces(self, h, chat, req, r: Request, stops, usage: dict) -> Iterator[Tuple[int, dict, Optional[str]]]:
        """(choice, delta, finish_reason or None). A delta holds content, reasoning_content or tool_calls."""
        tools = self._tools(req) if chat else None
        one_call = req.get("parallel_tool_calls") is False
        detok = [Detokenizer(self.tok) for _ in range(r.n)]
        parser = [self._parser(chat, req, r.prompt, stops) for _ in range(r.n)]
        calls = [ToolCalls(self.tok, tools) for _ in range(r.n)]
        done = [False] * r.n
        usage["completion_tokens"] = 0
        for i, t, reason in self._events(h, r):
            if done[i]:
                continue
            usage["completion_tokens"] += 1
            text = detok[i].add(t) if reason != "stop" else ""
            if reason:
                text += detok[i].finish()
            for kind, s in parser[i].feed(text, final=reason is not None):
                if kind == "tool":
                    parsed = calls[i].parse(s)
                    if parsed is None:  # not a valid call: show the client what the model wrote
                        end = self.tok.tool_call_end if reason is None else ""
                        yield i, {"content": self.tok.tool_call_start + s + end}, None
                        continue
                    if one_call:
                        parsed = [c for c in parsed if c["index"] == 0]
                    if parsed:
                        yield i, {"tool_calls": parsed}, None
                else:
                    yield i, {"reasoning_content" if kind == "reasoning" else "content": s}, None
            if parser[i].stopped:
                r.finish(i)
                reason = "stop"
            if reason:
                done[i] = True
                yield i, {}, "tool_calls" if reason == "stop" and calls[i].count else reason
        usage.update(prompt_tokens=len(r.prompt), total_tokens=len(r.prompt) + usage["completion_tokens"],
                     prompt_tokens_details={"cached_tokens": r.cached_tokens})

    def _reply(self, h, chat, req, r, stops, t0):
        usage: dict = {}
        msgs = [{"role": "assistant", "content": ""} for _ in range(r.n)]
        reasons = ["length"] * r.n
        for i, delta, reason in self._pieces(h, chat, req, r, stops, usage):
            for k, v in delta.items():
                msgs[i][k] = msgs[i][k] + v if k in msgs[i] else v
            reasons[i] = reason or reasons[i]
        choices = []
        for i, m in enumerate(msgs):
            if "tool_calls" in m:
                m["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in m["tool_calls"]]
                m["content"] = m["content"] or None
            choices.append({"index": i, "finish_reason": reasons[i],
                            **({"message": m} if chat else {"text": m["content"]})})
        h._json(200, {**self._head(chat, False), "choices": choices, "usage": usage,
                      "kvbranch": {"cached_prompt_tokens": r.cached_tokens, "seconds": round(time.perf_counter() - t0, 3)}})

    def _head(self, chat: bool, chunk: bool) -> dict:
        return {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24],
                "object": ("chat.completion.chunk" if chunk else "chat.completion") if chat else "text_completion",
                "created": int(time.time()), "model": self.model_id}

    def _stream(self, h, chat, req, r, stops, t0):
        h.start_stream()
        head, usage = self._head(chat, True), {}

        def send(i, delta, reason):
            body = {"delta": delta} if chat else {"text": delta.get("content", "")}
            h.send_event({**head, "choices": [{"index": i, "finish_reason": reason, **body}]})

        if chat:
            for i in range(r.n):
                send(i, {"role": "assistant", "content": ""}, None)
        for i, delta, reason in self._pieces(h, chat, req, r, stops, usage):
            send(i, delta, reason)
        if (req.get("stream_options") or {}).get("include_usage"):
            h.send_event({**head, "choices": [], "usage": usage})
        h.send_event(b"[DONE]")


def serve(app: App, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """A server ready for serve_forever(), with the engine running on its own thread."""
    srv = ThreadingHTTPServer((host, port), type("Handler", (_Handler,), {"app": app}))
    srv.daemon_threads = True
    app.engine.start()
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cache-gb", type=float, default=4.0, help="prefix-cache budget for KV snapshots")
    ap.add_argument("--memory-gb", type=float, help="limit for all KV, running requests included (default: what this "
                                                    "Mac's GPU can use, less the model and 2 GB)")
    ap.add_argument("--max-branches", type=int, default=16, help="completions decoded at the same time; more wait")
    ap.add_argument("--max-tokens", type=int, default=2048, help="longest reply when a request doesn't say")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    from mlx_lm import load

    model, tok = load(args.model)
    GB = 1 << 30
    room = mx.device_info()["max_recommended_working_set_size"] - mx.get_active_memory() - 2 * GB
    memory = int(args.memory_gb * GB) if args.memory_gb else max(room, GB // 2)
    engine = Engine(Session(model, tok), int(min(args.cache_gb * GB, memory)), args.max_branches, memory)
    srv = serve(App(engine, tok, args.model, args.verbose, args.max_tokens), args.host, args.port)
    print(f"kvbranch server: http://{args.host}:{args.port}/v1  (model {args.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
