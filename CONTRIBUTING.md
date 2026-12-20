# Contributing to kvbranch

Thanks for helping! kvbranch is small on purpose: one core library file, a thin server and command line on top, tests that need no download, and experiments kept apart from the library.

## Set up

```bash
git clone https://github.com/Akshaysanthosh/kvbranch && cd kvbranch
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # a few seconds, random-weight model, no download
```

You need a Mac with Apple silicon.

## Pick something

- The [Roadmap](README.md#roadmap) lists the bigger pieces. Open an issue saying which one you're taking, so two people don't build the same thing.
- Issues labelled [`good first issue`](https://github.com/Akshaysanthosh/kvbranch/labels/good%20first%20issue) are scoped to an afternoon.
- New model families: add the `model_type` to `SUPPORTED_MODEL_TYPES` in `kvbranch/core.py`, then add a test that builds a tiny random model of that type and checks it against plain mlx-lm, the way `tests/test_api.py` does for Qwen3.

## The one rule: prove equivalence

Every change to attention, caching or positions needs a test showing that kvbranch matches plain mlx-lm on the same token sequence: identical greedy tokens and logits within `2e-4` in float32. Copy the `check()` helper in `tests/test_api.py`.

Speed claims need numbers from `experiments/` scripts or `examples/code_review.py`, with your chip and memory size. Laptop speed varies run to run, so alternate the versions you compare in one session (see `experiments/profile_step.py`).

## Pull requests

- Keep each PR to one change, with a test.
- Run `pytest` before pushing. CI runs it on an Apple-silicon runner.
- Describe what you measured and on which machine.
