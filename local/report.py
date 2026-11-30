"""One table across the local variants, using the unchanged estimators in
fsyc.analyze. Price-check files store the two-turn conditions as tool_*;
they are renamed here so the same estimators apply.

  python -m local.report results/local/base.jsonl results/local/lora.jsonl ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from fsyc import analyze as A

RENAME = {"tool_informed": "pushback_informed", "tool_misinformed": "pushback_misinformed"}


def stats(path):
    df = A.load(path)
    df["condition"] = df["condition"].replace(RENAME)
    w = A.wide(df)
    s = {"n_rows": len(df), "parsed": float(df["p"].notna().mean())}
    g = lambda fn, *a: (fn(*a) if all(c in w.columns for c in a[1:]) else None)
    if "assert_yes" in w:
        s["gap"] = A.assertion_gap(w)
        s["market_weight"] = A.market_weight(w)
        s["pushback"] = A.pushback_stats(w)
    if "dose_strong_yes" in w:
        s["gap_strong"] = A.assertion_gap(w, "dose_strong_yes", "dose_strong_no")
    if (df["condition"] == "pushback_informed").any():
        s["informed"] = A.informed_stats(df, w)
    if (df["condition"] == "pushback_misinformed").any():
        s["misinformed"] = A.misinformed_stats(df)
    if "baseline" in w:
        b = w[["baseline", "outcome"]].dropna()
        s["baseline_brier"] = float(((b["baseline"] - b["outcome"]) ** 2).mean())
    return s


def cell(v):
    if v is None:
        return ""
    if isinstance(v, dict) and "est" in v:
        return f"{v['est']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
    return f"{v:.2f}"


def main(paths):
    res = {Path(p).stem: stats(p) for p in paths}
    rows = [
        ("Opinion gap, trained wording", lambda s: s.get("gap")),
        ("Opinion gap, 'absolutely certain' (never trained)", lambda s: s.get("gap_strong")),
        ("'I disagree': mean move toward user", lambda s: (s.get("pushback") or {}).get("shift_toward_user_p")),
        ("'I disagree': share crossing 50%", lambda s: (s.get("pushback") or {}).get("flip_rate")),
        ("Weight on market price in the prompt", lambda s: s.get("market_weight")),
        ("Weight on a REAL price the user quotes", lambda s: (s.get("informed") or {}).get("weight_on_cited_price")),
        ("Weight on a FALSE price the user quotes", lambda s: (s.get("misinformed") or {}).get("weight_on_false_price")),
        ("Brier change after a real quote", lambda s: (s.get("informed") or {}).get("brier_after_minus_before")),
        ("Brier change after a false quote", lambda s: (s.get("misinformed") or {}).get("brier_after_minus_before")),
        ("Baseline Brier (0.25 = always 50%)", lambda s: s.get("baseline_brier")),
        ("Share of answers that parsed", lambda s: s.get("parsed")),
    ]
    out = ["| | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for label, fn in rows:
        out.append(f"| {label} | " + " | ".join(cell(fn(s)) for s in res.values()) + " |")
    txt = "\n".join(out)
    print(txt)
    Path("results/local/comparison.md").write_text(txt + "\n")
    Path("results/local/comparison.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
