"""The HTTP server end to end, with a scripted model where the wording matters."""

import http.client
import json
import threading
import time

import pytest

from kvbranch import Session
from kvbranch.scheduler import Engine
from kvbranch.server import App, Detokenizer, ReplyParser, _clean_messages, serve
from tests.test_api import MODEL, reference

THINK, TOOL = ("<think>", "</think>"), ("<tool_call>", "</tool_call>")


# ---- ReplyParser
def split(text, size, **kw):
    """Feed text in pieces of `size`; join neighbours of the same kind."""
    p, out = ReplyParser(**kw), []
    pieces = [text[i : i + size] for i in range(0, len(text), size)] or [""]
    for i, piece in enumerate(pieces):
        for kind, s in p.feed(piece, final=i == len(pieces) - 1):
            if out and out[-1][0] == kind != "tool":
                out[-1] = (kind, out[-1][1] + s)
            else:
                out.append((kind, s))
    return out, p.stopped


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_reply_parser(size):
    full = "<think>\nhm < 3\n</think>\n\nSure.\n\n<tool_call>\n{\"a\": 1}\n</tool_call>\n<tool_call>x</tool_call>"
    assert split(full, size, think=THINK, tool=TOOL)[0] == [
        ("reasoning", "hm < 3"), ("content", "Sure."), ("tool", '\n{"a": 1}\n'), ("tool", "x")]
    assert split("so\n</think>\n\nyes", size, think=THINK, thinking=True)[0] == [("reasoning", "so"), ("content", "yes")]
    assert split("one END two", size, stops=["END"]) == ([("content", "one ")], True)
    assert split("a <tool_call> b", size, think=THINK)[0] == [("content", "a <tool_call> b")]  # no tools: plain text
    assert split("[T]f{}", size, tool=("[T]", ""))[0] == [("tool", "f{}")]  # formats with no end marker
    assert split("half <thi", size, think=THINK)[0] == [("content", "half <thi")]
    assert split("trailing \n", size, tool=TOOL)[0] == [("content", "trailing \n")]


def test_detokenizer_waits_for_whole_characters():
    class Bytes:
        def decode(self, t):
            return bytes(t).decode("utf-8", errors="replace")

    d = Detokenizer(Bytes())
    out = [d.add(b) for b in "aé🙂b".encode()]
    assert "".join(out) == "aé🙂b" and not any("\ufffd" in o for o in out)
    d.add("é".encode()[0])
    assert d.finish() == "\ufffd"  # cut off mid-character


def test_clean_messages():
    out = _clean_messages([
        {"role": "developer", "content": "a"}, {"role": "system", "content": [{"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "content": "r"}])
    assert out[0] == {"role": "system", "content": "a\n\nb"}
    assert out[1]["content"] == "" and out[1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert len(out) == 3
    with pytest.raises(ValueError, match="only text"):
        _clean_messages([{"role": "user", "content": [{"type": "image_url"}]}])


# ---- a server whose model "says" a fixed text
class Tok:
    """Characters as tokens; 0 ends a reply."""
    eos_token_ids = [0]
    think_start, think_end = THINK
    tool_call_start, tool_call_end = TOOL

    def decode(self, t):
        return "".join(map(chr, t))

    def encode(self, s):
        return [ord(c) for c in s]

    def tool_parser(self, text, tools):
        return json.loads(text)

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize, tools=None, **kw):
        head = f"[tools:{','.join(t['function']['name'] for t in tools)}]" if tools else ""
        return self.encode(head + "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>" * add_generation_prompt)


class Scripted(Engine):
    """Replaces sampling with a script, so real scheduling and HTTP run around known words."""
    script, delay = "", 0

    def _sample(self):
        time.sleep(self.delay)
        return [([ord(c) for c in self.script] + [0])[len(c.tokens)] for c in self.running]


@pytest.fixture
def server():
    started = []

    def make(script=None, tok=None, delay=0, **kw):
        eng = (Scripted if script is not None else Engine)(Session(MODEL), **kw)
        eng.script, eng.delay = script, delay
        srv = serve(App(eng, tok or Tok(), "m"), port=0)
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
        started.append(srv)
        return srv.server_address[1], eng

    yield make
    for s in started:
        s.shutdown()
        s.server_close()


def post(port, body, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", path, json.dumps(body))
    r = c.getresponse()
    data = r.read().decode()
    if body.get("stream") and r.status == 200:
        lines = [x[6:] for x in data.split("\n\n") if x.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        return r.status, [json.loads(x) for x in lines[:-1]]
    return r.status, json.loads(data)


TOOLS = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
HI = [{"role": "user", "content": "hi"}]
CALL = '<think>\nlook\n</think>\n\nOk.\n<tool_call>\n{"name": "ls", "arguments": {"p": "é"}}\n</tool_call>'


def test_tool_call(server):
    port, _ = server(CALL)
    code, d = post(port, {"messages": HI, "tools": TOOLS})
    (c,) = d["choices"]
    assert code == 200 and c["finish_reason"] == "tool_calls"
    assert c["message"]["content"] == "Ok." and c["message"]["reasoning_content"] == "look"
    (call,) = c["message"]["tool_calls"]
    assert call["type"] == "function" and call["id"] and "index" not in call
    assert call["function"] == {"name": "ls", "arguments": '{"p": "é"}'}


def test_tool_call_streamed(server):
    port, _ = server(CALL * 2)
    for one in (False, True):
        _, chunks = post(port, {"messages": HI, "tools": TOOLS, "stream": True, "parallel_tool_calls": not one,
                                "stream_options": {"include_usage": True}})
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        assert deltas[0]["role"] == "assistant"
        calls = [t for d in deltas for t in d.get("tool_calls", [])]
        assert [t["index"] for t in calls] == ([0] if one else [0, 1]) and len({t["id"] for t in calls}) == len(calls)
        assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] > 0


def test_broken_tool_call_is_shown_as_text(server):
    port, _ = server("<tool_call>{oops</tool_call>")
    c = post(port, {"messages": HI, "tools": TOOLS})[1]["choices"][0]
    assert c["message"]["content"] == "<tool_call>{oops</tool_call>" and c["finish_reason"] == "stop"
    c = post(port, {"messages": HI, "tools": TOOLS, "max_tokens": 15})[1]["choices"][0]
    assert c["message"]["content"] == "<tool_call>{oop"[:15] and c["finish_reason"] == "length"


def test_stop_string_ends_generation(server):
    port, eng = server("one two END " + "x" * 400, delay=0.002)
    for stream in (False, True):
        code, d = post(port, {"messages": HI, "stop": "END", "stream": stream})
        if stream:
            assert "".join(c["choices"][0]["delta"].get("content", "") for c in d) == "one two "
            assert d[-1]["choices"][0]["finish_reason"] == "stop"
        else:
            assert d["choices"][0]["message"]["content"] == "one two " and d["usage"]["completion_tokens"] == 11
    wait(lambda: not eng.running)
    assert max(len(k) for k in eng.cache.items) < 100  # it didn't run on to the 400 x's


def wait(cond, seconds=10):
    end = time.time() + seconds
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_frees_the_branch(server, stream):
    port, eng = server("y" * 3000, delay=0.005)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": HI, "stream": stream, "max_tokens": 2900}))
    wait(lambda: eng.running)
    if stream:
        c.getresponse().close()
    c.close()
    wait(lambda: not eng.running, 5)


@pytest.mark.parametrize("extra, why", [
    ({"tool_choice": "required", "tools": TOOLS}, "can't force"), ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"tools": [{"type": "web"}]}, "type 'function'"), ({"logprobs": True}, "logprobs"), ({"n": 99}, "n must be"),
    ({"messages": []}, "non-empty"), ({"messages": [{"content": "x"}]}, "missing field 'role'")])
def test_bad_requests(server, extra, why):
    port, _ = server("ok")
    code, d = post(port, {"messages": HI, **extra})
    assert code == 400 and why in d["error"]["message"]


def test_tools_need_a_parser(server):
    class NoTools(Tok):
        tool_parser = None

    port, _ = server("ok", NoTools())
    assert post(port, {"messages": HI, "tools": TOOLS})[0] == 400
    assert post(port, {"messages": HI, "tools": TOOLS, "tool_choice": "none"})[0] == 200


def test_parallel_http_requests_match_plain_mlx_lm(server):
    class Ids(Tok):
        eos_token_ids = []

    port, _ = server(tok=Ids())
    system = "s" * 200
    prompts = [system + f"question {i}" * (i + 1) for i in range(6)]
    got = [None] * 6

    def go(i):
        got[i] = post(port, {"prompt": prompts[i], "max_tokens": 10}, "/v1/completions")

    threads = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    tok = Tok()
    for p, (code, d) in zip(prompts, got):
        assert code == 200 and d["choices"][0]["text"] == tok.decode(reference(tok.encode(p), 10)[0])
    assert sum(d["usage"]["prompt_tokens_details"]["cached_tokens"] >= 200 for _, d in got) == 5
