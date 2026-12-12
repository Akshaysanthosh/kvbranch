"""kvbranch in 40 lines: one shared context, three branches, a snapshot and a rollback.

    python examples/quickstart.py                       # small model, ~0.4 GB download
    python examples/quickstart.py --model mlx-community/Qwen3-8B-4bit
"""

import argparse

from mlx_lm import load

from kvbranch import Session

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
args = ap.parse_args()

model, tok = load(args.model)
session = Session(model, tok)


def chat_tokens(messages, answer=False):
    return tok.apply_chat_template(messages, add_generation_prompt=answer, enable_thinking=False)


# The shared context: paid for once, however many branches use it.
story = "Mira found a brass key on the beach at dawn. It was warm, as if someone had just held it."
shared = [{"role": "system", "content": f"You are a storyteller. The story so far: {story}"}]
root = session.new_branch()
root.feed(chat_tokens(shared))

styles = ["horror", "comedy", "fairy tale"]
endings = root.fork(len(styles))  # O(layers): nothing is copied
for branch, style in zip(endings, styles):
    ask = shared + [{"role": "user", "content": f"Continue the story in two sentences, as {style}."}]
    branch.feed(chat_tokens(ask, answer=True)[len(chat_tokens(shared)):])  # only the new turn

snap = endings[0].snapshot()
for style, out in zip(styles, session.generate(endings, max_tokens=80)):
    print(f"--- {style}\n{tok.decode(out, skip_special_tokens=True).strip()}\n")

endings[0].rollback(snap)  # undo: branch 0 is back to just before it answered
print(f"branch 0 rolled back to position {endings[0].position}; ready to try again")
