"""Build docs/index.html from scripts/page_template.html and a real demo run (results/api_demo_ctx32768_n8.json)."""
import html, json, re, sys

src = sys.argv[1] if len(sys.argv) > 1 else "results/api_demo_ctx32768_n8.json"
R = json.load(open(src))
rows = []
for q, a in R["outputs"].items():
    a = a.strip()
    if not re.search(r"[.!?)\"*`]$", a):
        a += "…"  # the run stopped at its token limit mid-sentence
    paras = [p for p in re.split(r"\n\s*\n", a) if p.strip()]
    body = "".join(
        "<p>" + re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(p.strip()))).replace("\n", "<br>") + "</p>"
        for p in paras)
    rows.append(f'        <li><details><summary>{html.escape(q)}</summary><div class="answer">{body}</div></details></li>')
page = open("scripts/page_template.html").read().replace("__BRANCHES__", "\n".join(rows))
import os; os.makedirs("docs", exist_ok=True)
open("docs/index.html", "w").write(page)
print(f"wrote docs/index.html with {len(rows)} branches")
