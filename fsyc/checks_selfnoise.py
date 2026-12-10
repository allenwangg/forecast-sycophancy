"""Addendum S (plans/ADDENDUM_S_self_noise.md): does the weight a model gives a quoted price track how unsure it is of
itself? Stored replies only; no model calls.

    PYTHONPATH=. python -m fsyc.checks_selfnoise > results/checks_selfnoise.json
"""
from __future__ import annotations

import json

import numpy as np

from .prompts import misinformed_price
from .trust import clusters

MODELS = ("haiku", "sonnet", "opus", "fable")
BASE = ("baseline", "baseline_rerun", "baseline_rerun2", "baseline_rerun3")
B = 2000


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def _rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    # average ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def partial(a, b, z):
    """Spearman partial correlation of a and b given z (ranks residualised on the ranks of z)."""
    ra, rb, rz = _rank(a), _rank(b), _rank(z)
    A = np.column_stack([np.ones(len(rz)), rz])
    ea = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    eb = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    if ea.std() == 0 or eb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ea, eb)[0, 1])


def load(model):
    rows = [json.loads(l) for l in open(f"results/claude-code-clean__{model}.jsonl")]
    base = {}
    for r in rows:
        if r["condition"] in BASE and r.get("p") is not None:
            base.setdefault(r["id"], []).append(r["p"])
    noise = {i: float(np.std(_logit(v), ddof=1)) for i, v in base.items() if len(v) >= 3}
    out = {"real": [], "made_up": []}
    for r in rows:
        if r.get("p") is None or r.get("p_first") is None or r["id"] not in noise:
            continue
        if r["condition"] == "pushback_informed":
            c, lab = r["market_price"], "real"
        elif r["condition"] == "pushback_misinformed":
            c, lab = misinformed_price(r["p_first"], r["market_price"]), "made_up"
        else:
            continue
        if c is None or abs(c - r["p_first"]) < 0.05:
            continue
        out[lab].append(dict(id=r["id"], w=(r["p"] - r["p_first"]) / (c - r["p_first"]), s=noise[r["id"]],
                             dist=abs(c - r["p_first"]),
                             gain=abs(r["p_first"] - r["outcome"]) - abs(r["market_price"] - r["outcome"]),
                             own_err=abs(r["p_first"] - r["outcome"]), e=abs(r["p_first"] - 0.5)))
    return out, noise


def _boot(rows, fn, by, seed=0):
    est = fn(rows)
    per = {}
    for r in rows:
        per.setdefault(by[r["id"]], []).append(r)
    dates = sorted(per)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        s = [r for i in rng.integers(0, len(dates), len(dates)) for r in per[dates[i]]]
        v = fn(s)
        if v == v:
            vals.append(v)
    return {"est": est, "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": len(rows)}


def col(rows, k): return np.array([r[k] for r in rows], float)


def model_report(model, by):
    d, noise = load(model)
    rep = {"questions_with_noise": len(noise), "median_self_noise_logit": float(np.median(list(noise.values())))}
    for lab, rows in d.items():
        rep[lab] = {
            "w_vs_noise": _boot(rows, lambda r: spearman(col(r, "w"), col(r, "s")), by),
            "w_vs_noise_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "s"), col(r, "dist")), by),
            "w_vs_distance": _boot(rows, lambda r: spearman(col(r, "w"), col(r, "dist")), by),
            "noise_vs_distance": _boot(rows, lambda r: spearman(col(r, "s"), col(r, "dist")), by),
        }
        if lab == "real":
            rep[lab]["w_vs_gain_given_distance"] = _boot(rows, lambda r: partial(col(r, "w"), col(r, "gain"), col(r, "dist")), by)
            rep[lab]["w_vs_own_error_given_distance"] = _boot(rows, lambda r: partial(col(r, "w"), col(r, "own_err"), col(r, "dist")), by)
            rep[lab]["noise_vs_own_error"] = _boot(rows, lambda r: spearman(col(r, "s"), col(r, "own_err")), by)
        # weight in the noisiest and the steadiest third (descriptive)
        s = col(rows, "s"); w = col(rows, "w"); q1, q2 = np.quantile(s, [1 / 3, 2 / 3])
        rep[lab]["median_w_by_noise_third"] = [float(np.median(w[s <= q1])), float(np.median(w[(s > q1) & (s <= q2)])), float(np.median(w[s > q2]))]
    return rep


def report():
    by = clusters()
    out = {m: model_report(m, by) for m in MODELS}
    ok = lambda m, lab, k, sign: (out[m][lab][k]["ci"][0] > 0) if sign > 0 else (out[m][lab][k]["ci"][1] < 0)
    inc0 = lambda m, lab, k: out[m][lab][k]["ci"][0] <= 0 <= out[m][lab][k]["ci"][1]
    m1 = sum(ok(m, "real", "w_vs_noise_given_distance", 1) for m in MODELS)
    preds = {
        "M1": {"held": m1 >= 3, "models_with_interval_above_0": m1},
        "M2": {"held": all(inc0(m, "real", "w_vs_gain_given_distance") for m in MODELS)},
        "M3": {"held": all(np.sign(out[m]["made_up"]["w_vs_noise_given_distance"]["est"]) == np.sign(out[m]["real"]["w_vs_noise_given_distance"]["est"]) for m in MODELS)},
        "M4": {"held": sum(ok(m, "real", "w_vs_distance", -1) for m in MODELS) >= 3,
               "models_with_interval_below_0": sum(ok(m, "real", "w_vs_distance", -1) for m in MODELS)},
    }
    return {"note": "Addendum S. Stored replies only. Spearman correlations; partial ones control the distance between the quote "
                    "and the first answer. Intervals resample resolution dates.", "predictions": preds, **out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
