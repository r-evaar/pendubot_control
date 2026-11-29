# Tests

Run from the repository root with `python -m unittest tests.model tests.controllers tests.evaluation`. `animation.py` exposes the individual controller examples used by `debugging.ipynb`.

Run `python -m tests.ablation` for the paired correction screen. Use `--help` to select a budget, start or correction.

Run `python -m tests.ablation --correction-speed --cap 20 --repeats 11` for warmed safeguard timings.
