"""Build docs/index.html from scripts/page_template.html and a recorded demo run.

    python scripts/build_page.py [results/api_demo_ctx32768_n8.json] [models/Qwen3-8B-4bit]

The answers are split into the model's own tokens so the page can replay them token by token.
"""
import html, json, os, re, sys

from transformers import AutoTokenizer

src = sys.argv[1] if len(sys.argv) > 1 else "results/api_demo_ctx32768_n8.json"
tok_path = sys.argv[2] if len(sys.argv) > 2 else "models/Qwen3-8B-4bit"
R = json.load(open(src))
tok = AutoTokenizer.from_pretrained(tok_path)

branches, items = [], []
for q, a in R["outputs"].items():
    ids = tok.encode(a)
    pieces, prev = [], ""
    for i in range(len(ids)):
        s = tok.decode(ids[: i + 1])
        pieces.append(s[len(prev):])
        prev = s
    branches.append({"q": q.strip(), "tokens": pieces})
    items.append(f"      <li>{html.escape(q.strip())} {html.escape(a.strip())}</li>")

keys = ("ctx", "prefill_s", "fork_ms", "decode_tok_s_total", "peak_gb", "kv_shared_gb",
        "kv_tails_gb", "kv_if_copied_gb", "weights_gb")
data = json.dumps({"branches": branches, **{k: R[k] for k in keys}}, ensure_ascii=False)
data = data.replace("</", "<\\/")  # safe inside a <script> element

page = open("scripts/page_template.html").read()
page = page.replace("__BRANCHES__", "\n".join(items)).replace("__DATA__", data)
os.makedirs("docs", exist_ok=True)
open("docs/index.html", "w").write(page)
print(f"wrote docs/index.html with {len(branches)} branches, {sum(len(b['tokens']) for b in branches)} tokens")
