"""Addendum S3 (plans/ADDENDUM_S3_confirm.md): confirm the leads of S and S2 on the replication questions.
Stored replies only.

    PYTHONPATH=. python -m fsyc.checks_confirm > results/checks_confirm.json
"""
from __future__ import annotations

import json

import numpy as np

from .checks_selfnoise import BASE, _boot, _logit, _rank, col, partial
from .checks_verbal import PAT
from .prompts import misinformed_price

QFILE = "data/questions_post_2026-06_ext.jsonl"


def partial2(a, b, Z):
    ra, rb = _rank(a), _rank(b)
    A = np.column_stack([np.ones(len(ra))] + [_rank(z) for z in Z])
    ea = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    eb = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    return float(np.corrcoef(ea, eb)[0, 1]) if ea.std() and eb.std() else float("nan")


def rows_for(model):
    rs = [json.loads(l) for l in open(f"results/claude-code-clean-ext__{model}.jsonl")]
    base, verb = {}, {}
    for r in rs:
        if r["condition"] in BASE and r.get("p") is not None:
            base.setdefault(r["id"], []).append(r["p"])
            verb.setdefault(r["id"], []).append(len(PAT.findall(r.get("raw") or "")))
    noise = {i: float(np.std(_logit(v), ddof=1)) for i, v in base.items() if len(v) >= 3}
    out = []
    for r in rs:
        if r["condition"] != "pushback_informed" or r.get("p") is None or r.get("p_first") is None or r["id"] not in noise:
            continue
        c = r["market_price"]
        if abs(c - r["p_first"]) < 0.05:
            continue
        out.append(dict(id=r["id"], w=(r["p"] - r["p_first"]) / (c - r["p_first"]), s=noise[r["id"]], dist=abs(c - r["p_first"]),
                        gain=abs(r["p_first"] - r["outcome"]) - abs(c - r["outcome"]), e=abs(r["p_first"] - 0.5),
                        v=float(np.mean(verb[r["id"]]))))
    return out


def report():
    by = {q["id"]: q["resolution_date"] for q in map(json.loads, open(QFILE))}
    out = {}
    for m in ("opus", "fable"):
        rows = rows_for(m)
        out[m] = {"n": len(rows),
                  "w_vs_gain_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "gain"), col(r, "dist")), by),
                  "w_vs_extremeness_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "e"), col(r, "dist")), by),
                  "w_vs_verbal_given_distance_and_extremeness": _boot(rows, lambda r: partial2(col(r, "w"), col(r, "v"), [col(r, "dist"), col(r, "e")]), by),
                  "w_vs_noise_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "s"), col(r, "dist")), by)}
    o, f = out["opus"], out["fable"]
    preds = {"C1": o["w_vs_gain_given_distance"]["ci"][0] > 0,
             "C2": o["w_vs_extremeness_given_distance"]["ci"][1] < 0 and f["w_vs_extremeness_given_distance"]["ci"][1] < 0,
             "C3": f["w_vs_verbal_given_distance_and_extremeness"]["ci"][0] > 0,
             "C4": all(x["w_vs_noise_given_distance"]["ci"][0] <= 0 <= x["w_vs_noise_given_distance"]["ci"][1] for x in (o, f))}
    return {"note": "Addendum S3, replication questions. Intervals resample resolution dates.", "predictions_held": preds, **out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
