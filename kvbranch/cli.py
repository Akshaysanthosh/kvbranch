"""Command line: ask many questions about a folder that is read once.

    kvbranch ask ./my-repo "Where are the bugs?" "What is untested?"
    kvbranch ask ./my-repo                  # type questions; each one forks from the same context
    kvbranch serve --model mlx-community/Qwen3-8B-4bit
    kvbranch cache list
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Callable, List, Optional

GB = 1 << 30
INTRO = "Here are the contents of some files.\n\n"
MAX_CTX = 32768


class UserError(Exception):
    """Something the user can fix; printed without a traceback."""


def say(*a, **kw):
    print(*a, file=sys.stderr, flush=True, **kw)


# --------------------------------------------------------------------------------------
# Saved contexts
# --------------------------------------------------------------------------------------
class ContextStore:
    """Snapshots of contexts already read, on disk, removed oldest-used first over a size limit."""

    def __init__(self, folder: Optional[str] = None, max_bytes: int = 10 * GB):
        self.folder = folder or os.environ.get("KVBRANCH_CACHE") or os.path.expanduser("~/.cache/kvbranch")
        self.max_bytes = max_bytes

    def path(self, key: str) -> str:
        return os.path.join(self.folder, key + ".safetensors")

    def load(self, session, key: str):
        p = self.path(key)
        if not os.path.exists(p):
            return None
        try:
            snap = session.load(p)
        except (ValueError, RuntimeError, KeyError):  # damaged or from another version
            self.remove(p)
            return None
        os.utime(p)
        return snap

    def save(self, session, key: str, snap, info: dict) -> Optional[str]:
        """Write the snapshot; returns why not if it wasn't saved."""
        size = sum(seg.nbytes for seg in snap.path)
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        if size > self.max_bytes:
            return f"it needs {size / GB:.1f} GB, over the {self.max_bytes / GB:.0f} GB limit"
        if shutil.disk_usage(self.folder).free < size + 2 * GB:
            return "the disk is almost full"
        tmp = os.path.join(self.folder, f".{key}.{os.getpid()}.safetensors")
        old = os.umask(0o077)  # it holds the folder's contents: readable by this user only
        try:
            session.save(snap, tmp)
            os.replace(tmp, self.path(key))
            with open(os.path.join(self.folder, key + ".json"), "w") as f:
                json.dump(info, f)
        finally:
            os.umask(old)
            if os.path.exists(tmp):
                os.remove(tmp)
        self.trim()
        return None

    def entries(self) -> List[dict]:
        out = []
        for p in glob.glob(os.path.join(glob.escape(self.folder), "*.safetensors")):
            st = os.stat(p)
            try:
                with open(p[: -len(".safetensors")] + ".json") as f:
                    info = json.load(f)
            except (OSError, ValueError):
                info = {}
            out.append({"path": p, "bytes": st.st_size, "used": st.st_mtime, **info})
        return sorted(out, key=lambda e: e["used"])

    def trim(self):
        items = self.entries()
        total = sum(e["bytes"] for e in items)
        while len(items) > 1 and total > self.max_bytes:
            e = items.pop(0)
            total -= e["bytes"]
            self.remove(e["path"])

    def remove(self, path: str):
        for p in (path, path[: -len(".safetensors")] + ".json"):
            if os.path.exists(p):
                os.remove(p)


# --------------------------------------------------------------------------------------
# Choosing a model and a context size that fit this Mac
# --------------------------------------------------------------------------------------
def default_model(ram: int) -> str:
    return "mlx-community/Qwen3-8B-4bit" if ram >= 16 * GB else "mlx-community/Qwen3-4B-4bit"


def resolve_model(model: str):
    """(path or repo id to load, weight bytes, config). Says how big a download is before it starts."""
    if not os.path.isdir(model):
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download

        try:
            local = snapshot_download(model, local_files_only=True)
            if not glob.glob(os.path.join(local, "*.safetensors")):
                raise FileNotFoundError
            model = local
        except Exception:
            try:
                files = HfApi().model_info(model, files_metadata=True).siblings
                with open(hf_hub_download(model, "config.json")) as f:
                    cfg = json.load(f)
            except Exception as e:
                raise UserError(f"can't find the model {model!r} here or on Hugging Face ({type(e).__name__})")
            weights = sum(f.size or 0 for f in files if f.rfilename.endswith(".safetensors"))
            say(f"Downloading {model} ({weights / GB:.1f} GB, once only)")
            return model, weights, cfg
    weights = sum(os.path.getsize(p) for p in glob.glob(os.path.join(model, "*.safetensors")))
    if not weights or not os.path.exists(os.path.join(model, "config.json")):
        raise UserError(f"{model} doesn't hold an MLX model (config.json and .safetensors files)")
    with open(os.path.join(model, "config.json")) as f:
        return model, weights, json.load(f)


def kv_bytes_per_token(cfg: dict) -> int:
    """float16 K and V for one token. An upper bound for hybrid models, whose recurrent layers store none."""
    c = cfg.get("text_config") or cfg
    heads = c["num_attention_heads"]
    head_dim = c.get("head_dim") or c["hidden_size"] // heads
    return 2 * 2 * c["num_hidden_layers"] * (c.get("num_key_value_heads") or heads) * head_dim


def fit_context(weights: int, per_token: int, limit: int, exact: bool) -> int:
    """Most context tokens that fit in `limit` bytes of GPU memory. Compacting to 8 bits briefly holds both
    copies; 1.5 GB is left for the questions, answers and working memory."""
    copies = 1.0 if exact else 1.55
    return max(0, int((limit - weights - 1.5 * GB) / (per_token * copies)))


# --------------------------------------------------------------------------------------
# ask
# --------------------------------------------------------------------------------------
def read_context(session, tokens: List[int], bits: Optional[int], progress: Callable[[int, int], None]):
    root = session.new_branch()
    for i in range(0, len(tokens), 2048):
        root.feed(tokens[i : i + 2048])
        progress(min(i + 2048, len(tokens)), len(tokens))
    snap = root.snapshot()
    root.free()
    return session.compact(snap, bits=bits)


def answer(session, snap, prompts: List[List[int]], max_tokens: int, stop: set,
           on_token: Callable[[int, List[int]], None] = lambda i, toks: None,
           on_done: Callable[[int, List[int], bool], None] = lambda i, toks, finished: None):
    """Fork one branch per prompt and decode them together. on_done(i, tokens, finished) is called as each
    answer ends; finished is False if it ran out of max_tokens. Returns (answers, session.memory)."""
    from .core import greedy
    import mlx.core as mx

    kids = [session.new_branch(snap) for _ in prompts]
    for k, p in zip(kids, prompts):
        k.feed(p)
    outs: List[List[int]] = [[] for _ in prompts]
    active = list(range(len(prompts)))
    while active:
        toks = greedy(mx.stack([kids[i].logits for i in active])).tolist()
        still = []
        for i, t in zip(active, toks):
            if t in stop:
                on_done(i, outs[i], True)
                continue
            outs[i].append(t)
            on_token(i, outs[i])
            if len(outs[i]) >= max_tokens:
                on_done(i, outs[i], False)
            else:
                still.append(i)
        if still:
            session.step([kids[i] for i in still], [outs[i][-1] for i in still])
        active = still
    mem = session.memory(kids)
    for k in kids:
        k.free()
    return outs, mem


def _names(names: List[str], most: int = 8) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _bar(tty: bool):
    t0 = time.perf_counter()

    def progress(done, total):
        dt = time.perf_counter() - t0
        left = dt / done * (total - done)
        if tty:
            say(f"\rReading {done:,} of {total:,} tokens, about {left:.0f} s left   ", end="" if done < total else "\n")
        elif done >= total:
            say(f"Read {total:,} tokens in {dt:.0f} s")

    return progress


def ask(a) -> int:
    if not os.path.exists(a.path):
        raise UserError(f"no such file or folder: {a.path}")
    import mlx.core as mx
    from mlx_lm import load

    from . import context
    from .core import Session

    info = mx.device_info()
    source, weights, cfg = resolve_model(a.model or default_model(info["memory_size"]))
    fits = fit_context(weights, kv_bytes_per_token(cfg), info["max_recommended_working_set_size"], a.exact)
    longest = (cfg.get("text_config") or cfg).get("max_position_embeddings") or MAX_CTX
    if fits < (a.ctx or 1024):
        hint = f"Try --ctx {fits // 1024 * 1024}" if fits >= 2048 else "Try a smaller --model"
        raise UserError(f"{a.ctx or 1024:,} tokens of context won't fit in this Mac's memory with this model. {hint}.")
    ctx_size = a.ctx or min(MAX_CTX, fits, longest - 2048)

    say("Loading the model")
    model, tok = load(source)
    session = Session(model, tok)
    opening, question = context.chat_parts(tok, INTRO)
    ctx = context.build(a.path, tok, ctx_size - len(opening))
    if not ctx.files:
        raise UserError(f"found no text files to read in {a.path}")
    say(f"Context: {len(ctx.files)} file{'s' * (len(ctx.files) != 1)}, {len(ctx.tokens):,} tokens")
    if ctx.cut:
        say(f"  the file was cut to fit {ctx_size:,} tokens (--ctx changes this)")
    if ctx.left_out:
        say(f"  left out, no room in {ctx_size:,} tokens: {_names(ctx.left_out)}")
    if ctx.secrets:
        say(f"  skipped, may hold secrets: {_names(ctx.secrets)}")

    tokens = opening + ctx.tokens
    bits = None if a.exact else 8
    key = hashlib.sha256(json.dumps([session._fingerprint(), bits, tokens]).encode()).hexdigest()[:32]
    store = ContextStore()
    t0 = time.perf_counter()
    snap = None if a.no_cache else store.load(session, key)
    cached = snap is not None
    if cached:
        say("Already read: using the saved copy")
    else:
        snap = read_context(session, tokens, bits, _bar(sys.stderr.isatty()))
        if not a.no_cache:
            why = store.save(session, key, snap, {"folder": os.path.abspath(a.path), "tokens": len(tokens),
                                                  "model": a.model or os.path.basename(source)})
            say(f"Not saved for next time: {why}" if why else "Saved, so the next run skips this step")
    read_s = time.perf_counter() - t0
    stop = set(getattr(tok, "eos_token_ids", []) or [])
    text = lambda toks: tok.decode(toks, skip_special_tokens=True).strip()

    def run(questions: List[str]) -> dict:
        results = [None] * len(questions)
        live = len(questions) == 1 and not a.json  # one answer: print it as it is written
        shown = [""]

        def on_token(i, toks):
            if live:
                s = tok.decode(toks, skip_special_tokens=True)
                if not s.endswith("\ufffd"):
                    print(s[len(shown[0]):], end="", flush=True)
                    shown[0] = s

        def on_done(i, toks, finished):
            results[i] = {"question": questions[i], "answer": text(toks), "finished": finished}
            if a.json:
                return
            if not live:
                print(f"\n## {questions[i]}\n{results[i]['answer']}", end="")
            print("" if finished else f"\n[cut off at {a.max_tokens} tokens; --max-tokens allows more]", flush=True)

        mx.reset_peak_memory()
        t = time.perf_counter()
        outs, mem = answer(session, snap, [question(q) for q in questions], a.max_tokens, stop, on_token, on_done)
        dt = time.perf_counter() - t
        n = sum(map(len, outs))
        stats = {"seconds": round(dt, 2), "tokens": n, "peak_gb": round(mx.get_peak_memory() / GB, 2),
                 "context_gb": round(mem["total_bytes"] / GB, 2),
                 "context_if_copied_gb": round(mem["naive_copy_bytes"] / GB, 2)}
        if not a.json:
            line = f"\n{len(outs)} answer{'s' * (len(outs) != 1)}, {n} tokens in {dt:.1f} s. Peak memory {stats['peak_gb']} GB"
            if len(outs) > 1:
                line += f"; the context takes {stats['context_gb']} GB, or {stats['context_if_copied_gb']} GB copied per question"
            say(line + ".")
        return {"answers": results, **stats}

    questions = list(a.questions)
    if not questions and not sys.stdin.isatty():
        questions = [q.strip() for q in sys.stdin if q.strip()]
        if not questions:
            raise UserError("no questions given")
    if questions:
        res = run(questions)
        if a.json:
            print(json.dumps({"files": ctx.files, "left_out": ctx.left_out, "context_tokens": len(tokens),
                              "context_cached": cached, "read_seconds": round(read_s, 2), **res}, indent=2))
        return 0
    if a.json:
        raise UserError("--json needs questions on the command line or on standard input")
    say("Ask anything about it. Each question starts fresh from the same context. Ctrl-D to leave.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            say()
            return 0
        if q:
            run([q])


def cache(a) -> int:
    store = ContextStore()
    items = store.entries()
    if a.action == "clear":
        for e in items:
            store.remove(e["path"])
        print(f"Removed {len(items)} saved context{'s' * (len(items) != 1)} ({sum(e['bytes'] for e in items) / GB:.1f} GB)")
        return 0
    for e in reversed(items):
        used = time.strftime("%Y-%m-%d %H:%M", time.localtime(e["used"]))
        print(f"{e['bytes'] / GB:5.2f} GB  {used}  {e.get('tokens', 0):>7,} tokens  {e.get('folder', '?')}  ({e.get('model', '?')})")
    print(f"{len(items)} saved in {store.folder}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve"]:
        from .server import main as serve

        serve(argv[1:])
        return 0
    ap = argparse.ArgumentParser(prog="kvbranch", description="Read a long context once, then branch from it.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ask", help="ask questions about a file or folder, all answered together")
    p.add_argument("path")
    p.add_argument("questions", nargs="*", help="leave out to type questions one at a time")
    p.add_argument("--model", help="Hugging Face repo id or local path (default: a Qwen3 that fits this Mac)")
    p.add_argument("--ctx", type=int, help=f"most context tokens to read (default: up to {MAX_CTX}, as memory allows)")
    p.add_argument("--max-tokens", type=int, default=512, help="longest answer, in tokens (default: 512)")
    p.add_argument("--exact", action="store_true", help="keep the context in full precision (about twice the memory)")
    p.add_argument("--no-cache", action="store_true", help="don't use or save a copy of the context on disk")
    p.add_argument("--json", action="store_true", help="print one JSON object")
    p.set_defaults(fn=ask)
    sub.add_parser("serve", help="run the OpenAI-compatible server (kvbranch serve --help)")
    p = sub.add_parser("cache", help="list or clear saved contexts")
    p.add_argument("action", choices=["list", "clear"])
    p.set_defaults(fn=cache)
    a = ap.parse_args(argv)
    if a.cmd == "ask" and (a.max_tokens < 1 or (a.ctx is not None and a.ctx < 256)):
        ap.error("--max-tokens must be at least 1 and --ctx at least 256")
    try:
        return a.fn(a)
    except UserError as e:
        say(f"kvbranch: {e}")
        return 1
    except KeyboardInterrupt:
        say()
        return 130


if __name__ == "__main__":
    sys.exit(main())
