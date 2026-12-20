"""Turn a file or folder into one shared prompt that many questions can fork from."""

from __future__ import annotations

import fnmatch
import os
import subprocess
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

MAX_FILE_BYTES = 400_000
SKIP_DIRS = {"node_modules", "__pycache__", "venv", "dist", "build", "target", "vendor", "site-packages"}
LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "cargo.lock",
             "gemfile.lock", "composer.lock", "pipfile.lock", "go.sum", "bun.lock"}
SECRETS = [".env", ".env.*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore", "id_rsa*", "id_ed25519*",
           "id_ecdsa*", ".npmrc", ".netrc", ".pypirc", "credentials*", "secrets*.*", "service-account*.json"]
NOT_SECRETS = {".env.example", ".env.sample", ".env.template"}
MANIFESTS = {"pyproject.toml", "package.json", "cargo.toml", "go.mod", "gemfile", "pom.xml", "package.swift"}
_CONTEXT, _QUESTION = "@@KVBRANCH_CONTEXT@@", "@@KVBRANCH_QUESTION@@"


def encode_text(tok, text: str) -> List[int]:
    """Tokens for untrusted text: strings like <|im_end|> inside a file stay plain text."""
    return list(tok.encode(text, add_special_tokens=False, split_special_tokens=True))


def chat_parts(tok, intro: str) -> Tuple[List[int], Callable[[str], List[int]]]:
    """Split one chat-templated user turn into a shared opening and a per-branch ending.

    Returns (opening tokens, f(question) -> tokens). opening + context + f(question) is a complete
    chat prompt, so the context can be fed once and every question forked from it."""
    tmpl = tok.apply_chat_template([{"role": "user", "content": _CONTEXT + _QUESTION}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    head, rest = tmpl.split(_CONTEXT)
    _, tail = rest.split(_QUESTION)
    enc = lambda t: list(tok.encode(t, add_special_tokens=False))
    return enc(head + intro), lambda q: enc("\n\n---\nQuestion: ") + encode_text(tok, q) + enc(tail)


@dataclass
class Context:
    tokens: List[int] = field(default_factory=list)
    files: List[str] = field(default_factory=list)      # included
    left_out: List[str] = field(default_factory=list)   # didn't fit the token budget
    secrets: List[str] = field(default_factory=list)    # skipped: looks like credentials
    cut: bool = False                                   # the only file was cut to fit


def is_secret(name: str) -> bool:
    name = name.lower()
    return name not in NOT_SECRETS and any(fnmatch.fnmatch(name, p) for p in SECRETS)


def list_files(root: str) -> List[str]:
    """Paths relative to root: git's view of the folder if it is in a repo (honours .gitignore), else a walk."""
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, check=True).stdout
        names = {os.fsdecode(n) for n in out.split(b"\0") if n}
    except (OSError, subprocess.CalledProcessError):
        names = set()
    if not names:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            names.update(os.path.relpath(os.path.join(d, f), root) for f in files)
    full = lambda n: os.path.join(root, n)
    return sorted((n for n in names if os.path.isfile(full(n)) and not os.path.islink(full(n))), key=_order)


def _order(name: str):
    """README and manifests first, then code near the top of the tree; tests last."""
    parts = name.lower().split(os.sep)
    base = parts[-1]
    if len(parts) == 1 and base.startswith("readme"):
        rank = 0
    elif len(parts) == 1 and base in MANIFESTS:
        rank = 1
    elif any(p.startswith("test") for p in parts):
        rank = 3
    else:
        rank = 2
    return rank, len(parts), name


def read_text(path: str):
    """The file's text, or None if it is binary, empty, or too large to be something people wrote."""
    if not 0 < os.path.getsize(path) <= MAX_FILE_BYTES:
        return None
    with open(path, "rb") as f:
        data = f.read()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def build(path: str, tok, budget: int) -> Context:
    """Read a file or folder into at most `budget` tokens. Whole files only; what doesn't fit is listed."""
    ctx = Context()
    if os.path.isfile(path):
        root, names = os.path.split(os.path.abspath(path))[0], [os.path.basename(path)]
    else:
        root, names = path, list_files(path)
    single = len(names) == 1 and os.path.isfile(path)
    for name in names:
        base = os.path.basename(name)
        if not single:  # a file named explicitly is always read
            if is_secret(base):
                ctx.secrets.append(name)
                continue
            if base.lower() in LOCKFILES or base.lower().endswith((".min.js", ".min.css", ".svg", ".map")):
                continue
        text = read_text(os.path.join(root, name))
        if text is None:
            continue
        toks = encode_text(tok, f"# file: {name}\n{text}\n")
        room = budget - len(ctx.tokens)
        if len(toks) > room:
            if not single:
                ctx.left_out.append(name)
                continue
            toks, ctx.cut = toks[:room], True
        ctx.tokens += toks
        ctx.files.append(name)
    return ctx
