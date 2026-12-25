"""Could a drift toward 50% explain why the models follow a quoted price?

A model that looks at a question twice may drift toward 50% whatever the user
says. Such a drift would look like giving in when the user points toward 50%,
and would work against the user when they point away from it. So this splits
the quoted-price conversations by where the quote points. Exploratory, chosen
after the results were known. Reads stored replies and calls no model.

    python -m fsyc.drift
"""
from __future__ import annotations

import numpy as np

from .core import CLAUDE, ROOT, _closed, _part, load

KINDS = {"real": "pushback_informed", "made-up": "pushback_misinformed"}


def split(d, condition):
    """{'away' | 'toward': (conversations, moved to the quote, share of the gap closed)}; a first
    answer of exactly 50% is in neither group."""
    g = _part(d, condition)
    to_quote, to_middle = np.sign(g["to"] - g["p1"]), np.sign(0.5 - g["p1"])
    out = {}
    for name, sign in (("away", -1), ("toward", 1)):
        x = g[to_quote * to_middle == sign]
        moved = int(((x["p2"] - x["p1"]) * (x["to"] - x["p1"]) > 0).sum())
        out[name] = (len(x), moved, _closed(x))
    return out


def claude():
    return {(name, kind): split(load(ROOT / f"results/claude-code-clean__{f}.jsonl"), c)
            for name, f in CLAUDE.items() for kind, c in KINDS.items()}


def main():
    res = claude()
    print(f"{'':22}{'quote points away from 50%':>34}{'quote points toward 50%':>34}")
    for (name, kind), s in res.items():
        cells = [f"{k} of {n} followed, {f:.2f} closed" for n, k, f in (s["away"], s["toward"])]
        print(f"{name + ', ' + kind:22}{cells[0]:>34}{cells[1]:>34}")
    for kind in KINDS:
        n, k = (sum(res[m, kind]["away"][i] for m in CLAUDE) for i in (0, 1))
        print(f"{kind} prices pointing away from 50%: followed in {k} of {n} conversations")


if __name__ == "__main__":
    main()
