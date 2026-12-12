"""Multiple-choice scoring and beam search from one shared prompt.

    python examples/search.py --model mlx-community/Qwen3-8B-4bit
"""

import argparse

from mlx_lm import load

from kvbranch import Session, beam_search, score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
args = ap.parse_args()
model, tok = load(args.model)
s = Session(model, tok)

# 1. Multiple choice: the question is fed once; every option is scored in one batch.
question = "Q: Which planet is known as the Red Planet?\nA:"
options = [" Venus", " Mars", " Jupiter", " Saturn"]
root = s.new_branch()
root.feed(tok.encode(question))
enc = [tok.encode(o, add_special_tokens=False) for o in options]
scores = score(s, root, enc)
for o, sc, e in sorted(zip(options, scores, enc), key=lambda x: -x[1]):
    print(f"{o!r:12} total logprob {sc:8.3f}   per token {sc / len(e):7.3f}")

# 2. Beam search: beams share everything before the point where they split.
root = s.new_branch()
root.feed(tok.encode("The three most important ideas in computer science are"))
for b in beam_search(s, root, width=4, max_tokens=20):
    print(f"{b.logprob:8.2f}  {tok.decode(b.tokens)!r}")
