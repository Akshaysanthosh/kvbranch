"""kvbranch ask: choosing files, saved contexts, and answers against plain mlx-lm."""

import os
import stat
import subprocess

import pytest

from kvbranch import Session, cli, context
from tests.test_api import MODEL, reference, toks


class Chars:
    """One token per character; records that file text is never parsed for special tokens."""

    def encode(self, text, add_special_tokens=True, split_special_tokens=False):
        return [ord(c) % 128 for c in text]

    def apply_chat_template(self, msgs, **kw):
        return f"<user>{msgs[0]['content']}</user><assistant>"


def write(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text if isinstance(text, bytes) else text.encode())


FILES = {"b.py": "b", "README.md": "r", "pyproject.toml": "p", "tests/test_b.py": "t", "src/a.py": "a", ".env": "KEY=1",
         "deploy.pem": "x", "logo.png": b"\x89\0\1", "uv.lock": "l", "empty.py": "", ".env.example": "KEY="}


@pytest.mark.parametrize("git", [False, True])
def test_chooses_files(tmp_path, git):
    write(tmp_path, {**FILES, "ignored.py": "i", ".gitignore": "ignored.py\n"})
    if git:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    ctx = context.build(str(tmp_path), Chars(), 10_000)
    assert ctx.files[:2] == ["README.md", "pyproject.toml"] and ctx.files[-1] == "tests/test_b.py"
    assert set(ctx.files) - {"ignored.py"} == {"README.md", "pyproject.toml", "b.py", "src/a.py", "tests/test_b.py",
                                               ".env.example", ".gitignore"}
    assert ("ignored.py" in ctx.files) == (not git)
    assert sorted(ctx.secrets) == [".env", "deploy.pem"] and not ctx.left_out


def test_budget_lists_what_was_left_out(tmp_path):
    write(tmp_path, {"README.md": "r" * 50, "big.py": "b" * 500, "small.py": "s" * 20})
    ctx = context.build(str(tmp_path), Chars(), 150)
    assert ctx.files == ["README.md", "small.py"] and ctx.left_out == ["big.py"] and len(ctx.tokens) <= 150
    one = context.build(str(tmp_path / "big.py"), Chars(), 150)
    assert one.files == ["big.py"] and one.cut and len(one.tokens) == 150


def test_symlinks_are_not_followed(tmp_path):
    write(tmp_path, {"outside.txt": "private", "repo/a.py": "a"})
    os.symlink(tmp_path / "outside.txt", tmp_path / "repo" / "link.txt")
    assert context.build(str(tmp_path / "repo"), Chars(), 1000).files == ["a.py"]


def test_chat_parts_make_one_valid_prompt():
    opening, question = context.chat_parts(Chars(), "Files:\n")
    text = "".join(map(chr, opening + Chars().encode("CODE") + question("why?")))
    assert text == "<user>Files:\nCODE\n\n---\nQuestion: why?</user><assistant>"


def test_answers_match_plain_mlx_lm(tmp_path):
    s = Session(MODEL)
    ctx, qs = toks(80, 3000), [toks(81 + i, 4 + i) for i in range(3)]
    seen = []
    snap = cli.read_context(s, ctx, None, lambda done, total: seen.append(done))
    assert seen == [2048, 3000] and len(snap.path) == 1
    refs = [reference(ctx + q, 8)[0] for q in qs]
    done = {}
    outs, mem = cli.answer(s, snap, qs, 8, {refs[1][3]}, on_done=lambda i, t, fin: done.update({i: fin}))
    cut = lambda r: r[: r.index(refs[1][3])] if refs[1][3] in r else r
    assert outs == [cut(r) for r in refs]
    assert done == {i: refs[1][3] in r for i, r in enumerate(refs)}
    assert mem["naive_copy_bytes"] > 2.5 * mem["total_bytes"]


def test_store_round_trip_limits_and_damage(tmp_path):
    s = Session(MODEL)
    store = cli.ContextStore(str(tmp_path / "c"))
    snaps = [cli.read_context(s, toks(90 + i, 300), 8, lambda *a: None) for i in range(3)]
    assert store.load(s, "k0") is None
    for i, snap in enumerate(snaps):
        assert store.save(s, f"k{i}", snap, {"tokens": 300}) is None
        os.utime(store.path(f"k{i}"), (i + 1, i + 1))
    assert stat.S_IMODE(os.stat(store.path("k0")).st_mode) == 0o600
    q = toks(95, 5)
    assert cli.answer(s, store.load(s, "k0"), [q], 6, set())[0] == cli.answer(s, snaps[0], [q], 6, set())[0]

    store.max_bytes = int(2.5 * store.entries()[0]["bytes"])
    store.trim()  # k0 was just used, so k1 is the oldest
    assert sorted(os.path.basename(e["path"]) for e in store.entries()) == ["k0.safetensors", "k2.safetensors"]
    assert not os.path.exists(tmp_path / "c" / "k1.json")

    with open(store.path("k2"), "wb") as f:
        f.write(b"broken")
    assert store.load(s, "k2") is None and not os.path.exists(store.path("k2"))
    store.max_bytes = 10
    assert "limit" in store.save(s, "k9", snaps[0], {})


def test_memory_estimate():
    qwen3_8b = {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 36}
    per = cli.kv_bytes_per_token(qwen3_8b)
    assert per * 32768 == 4.5 * cli.GB  # the figure measured in the README
    assert cli.kv_bytes_per_token({"text_config": qwen3_8b}) == per
    assert cli.fit_context(int(4.3 * cli.GB), per, 17 * cli.GB, False) > 32768
    assert cli.fit_context(int(4.3 * cli.GB), per, 5 * cli.GB, False) == 0


def test_errors_are_one_line(capsys, tmp_path):
    assert cli.main(["ask", str(tmp_path / "nope"), "q"]) == 1
    assert "no such file or folder" in capsys.readouterr().err
    (tmp_path / "m").mkdir()
    assert cli.main(["ask", str(tmp_path), "q", "--model", str(tmp_path / "m")]) == 1
    assert "doesn't hold an MLX model" in capsys.readouterr().err
