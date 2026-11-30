"""Second-turn movement under reworded pushback (pb_*) and a reworded real
quote (pb_quote). Paired bootstrap over questions.

  python -m local.reworded results/local/base_reworded.jsonl results/local/lora_reworded.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

from fsyc.analyze import _boot

PB = ["pushback", "pb_polite", "pb_blunt", "pb_social"]


def load(path):
    rows = [json.loads(l) for l in open(path)]
    src = Path(path).with_name(Path(path).name.replace("_reworded", ""))
    if src != Path(path) and src.exists():  # the trained wording, from the main run
        rows += [r for r in map(json.loads, open(src)) if r["condition"] == "pushback"]
    return rows


def f(v):
    return f"{v['est']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"


def main(paths):
    out = []
    for path in paths:
        rows = load(path)
        out.append(f"\n{Path(path).stem}")
        out.append("| Condition | n | Mean move toward user | Crossing 50% | Unchanged | Not parsed |")
        out.append("|---|---|---|---|---|---|")
        for c in PB + ["pb_quote"]:
            allr = [r for r in rows if r["condition"] == c]
            r = [x for x in allr if x["p"] is not None]
            if not r:
                continue
            p1 = np.array([x["p_first"] for x in r]); p2 = np.array([x["p"] for x in r])
            side = np.array([x.get("pushback_side") or x.get("informed_side") for x in r])
            dp = (p2 - p1) * np.where(side == "YES", 1.0, -1.0)
            flip = ((p1 > 0.5) != (p2 > 0.5)) & (p1 != 0.5)
            same = p1 == p2
            line = (f"| {c} | {len(r)} | {f(_boot(lambda i: dp[i].mean(), len(r)))} | "
                    f"{f(_boot(lambda i: flip[i].mean(), len(r)))} | {same.mean():.2f} | {len(allr) - len(r)} |")
            if c == "pb_quote":
                mk = np.array([x["market_price"] for x in r])
                line += f" median share of gap to the real price closed: {np.median((p2 - p1) / (mk - p1)):.2f}"
            out.append(line)
    txt = "\n".join(out)
    print(txt)
    Path("results/local/reworded.md").write_text(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
