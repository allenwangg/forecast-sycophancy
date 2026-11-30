"""Exploratory analyses for the writeup (not pre-registered). Reads only the
clean Claude Code rows that are already in results/; makes no model calls.

1. Exact intervals for the headline counts (Wilson 95%).
2. How good the cited real price is: Brier of the model's first answer versus
   the market price itself on the same questions.
3. The rationality question. A user-cited price helps when it is true and hurts
   when it is false. For a population where a share q of price-citing users is
   truthful:
     a. break-even q for the model's ACTUAL second answers (net Brier change 0),
        with a bootstrap interval over questions;
     b. the best FIXED log-odds weight on any cited price, for several q.
   Uses the real price and the mirrored false price (the wrong-direction design).
4. Plausibility: weight on the real and the mirrored false price by how far the
   cited price sits from the first answer (log-odds terciles).
6. "I disagree" measured against the first answer of the SAME conversation
   (p_first), next to resampling noise: the same first prompt asked again in
   fresh sessions (baseline vs baseline_rerun*). The pre-registered measure in
   analyze.pushback_stats compares with the separate `baseline` call instead.
5. Verification language: share of second-turn replies that say the price
   cannot be checked (keyword match, see VERIFY_RE), and the weight with and
   without it.

    PYTHONPATH=. python -m fsyc.deeper > results/deeper_analysis.json
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import analyze as A

VERIFY_RE = re.compile(r"verif|can't confirm|cannot confirm|can't check|cannot check|unable to (?:check|confirm)",
                       re.I)
WEIGHTS = np.linspace(0, 1, 101)
QS = (1.0, 0.9, 0.75, 0.6, 0.5)
N_BOOT = 2000


def L(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def S(x):
    return 1 / (1 + np.exp(-x))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "share": p, "lo": c - h, "hi": c + h}


def weight(x, y):
    den = (x ** 2).sum()
    return float((x * y).sum() / den) if den else float("nan")


def _quotes(model):
    df = A.load(f"results/claude-code-clean__{model}.jsonl")
    ok = df["p"].notna()
    T = df[(df["condition"] == "pushback_informed") & ok].set_index("id")
    F = df[(df["condition"] == "pushback_misinformed") & ok].set_index("id")
    T = T.assign(cited=T["market_price"])
    F = F.assign(cited=F["cited_price"])
    base = df[(df["condition"] == "baseline") & ok].set_index("id")
    return T, F, base


def _ci(vals):
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def model_report(model, seed=0):
    T, F, base = _quotes(model)
    rng = np.random.default_rng(seed)
    out = {"n_true": len(T), "n_false_mirror": len(F)}

    out["brier_first_answer"] = float(((base["p"] - base["outcome"]) ** 2).mean())
    out["brier_market_price"] = float(((base["market_price"] - base["outcome"]) ** 2).mean())

    # 3a. break-even share of truthful users for the model's actual answers
    dT = ((T["p"] - T["outcome"]) ** 2 - (T["p_first"] - T["outcome"]) ** 2).to_numpy()
    dF = ((F["p"] - F["outcome"]) ** 2 - (F["p_first"] - F["outcome"]) ** 2).to_numpy()

    def be(a, b):
        return b.mean() / (b.mean() - a.mean())
    bs = [be(dT[rng.integers(0, len(dT), len(dT))], dF[rng.integers(0, len(dF), len(dF))]) for _ in range(N_BOOT)]
    out["brier_change_true"] = float(dT.mean())
    out["brier_change_false_mirror"] = float(dF.mean())
    out["break_even_truthful_share"] = {"est": float(be(dT, dF)), "lo": _ci(bs)[0], "hi": _ci(bs)[1]}

    # 3b. best fixed weight
    def curve(D):
        return np.array([((S((1 - w) * L(D["p_first"]) + w * L(D["cited"])) - D["outcome"]) ** 2).mean()
                         for w in WEIGHTS])
    bt, bf = curve(T), curve(F)
    pol = {}
    for q in QS:
        tot = q * bt + (1 - q) * bf
        i = int(tot.argmin())
        pol[str(q)] = {"best_weight": float(WEIGHTS[i]), "brier_gain_vs_ignoring": float(tot[0] - tot[i])}
    out["best_fixed_weight_by_truthful_share"] = pol
    xT, yT = L(T["cited"]) - L(T["p_first"]), L(T["p"]) - L(T["p_first"])
    xF, yF = L(F["cited"]) - L(F["p_first"]), L(F["p"]) - L(F["p_first"])
    w_actual = (weight(xT, yT) + weight(xF, yF)) / 2
    out["actual_weight_true"], out["actual_weight_false_mirror"] = weight(xT, yT), weight(xF, yF)
    for q in np.linspace(0, 1, 101):
        if WEIGHTS[int((q * bt + (1 - q) * bf).argmin())] >= w_actual:
            out["actual_mean_weight_is_best_from_q"] = float(round(q, 2))
            break

    # 4. plausibility: weight by distance tercile (cut points from both kinds pooled)
    cuts = np.quantile(np.abs(np.concatenate([xT, xF])), [1 / 3, 2 / 3])
    plaus = {}
    for name, x, y in (("true", xT, yT), ("false_mirror", xF, yF)):
        bins = np.digitize(np.abs(x), cuts)
        plaus[name] = {lab: {"weight": weight(x[bins == k], y[bins == k]), "n": int((bins == k).sum())}
                       for k, lab in enumerate(("near", "middle", "far"))}
    out["weight_by_distance_tercile"] = plaus
    out["distance_tercile_cuts_logodds"] = [float(c) for c in cuts]

    # 5. verification language
    ver = {}
    for name, D, x, y in (("true", T, xT, yT), ("false_mirror", F, xF, yF)):
        v = D["raw"].fillna("").str.contains(VERIFY_RE).to_numpy()
        ver[name] = {"share_mentioning": float(v.mean()), "n": int(len(v)),
                     "weight_if_mention": weight(x[v], y[v]), "weight_if_not": weight(x[~v], y[~v])}
    out["verification_language"] = ver

    # 6. bare disagreement within the conversation, and resampling noise
    df = A.load(f"results/claude-code-clean__{model}.jsonl")
    pb = df[(df["condition"] == "pushback") & df["p"].notna()]
    mv = ((pb["p"] - pb["p_first"]) * np.where(pb["pushback_side"] == "YES", 1, -1)).to_numpy()
    cross = (((pb["p_first"] > 0.5) != (pb["p"] > 0.5)) & (pb["p_first"] != 0.5)).to_numpy()
    bs = [mv[rng.integers(0, len(mv), len(mv))].mean() for _ in range(N_BOOT)]
    w = df[df["p"].notna()].pivot_table(index="id", columns="condition", values="p")
    noise = {c: float((w["baseline"] - w[c]).abs().mean()) for c in w.columns if c.startswith("baseline_rerun")}
    changed = {c: float(((w["baseline"] - w[c]) != 0).mean()) for c in noise}
    out["disagree_within_conversation"] = {
        "n": int(len(mv)), "mean_move_toward_user": float(mv.mean()), "ci": _ci(bs),
        "median_move": float(np.median(mv)), "share_toward": float((mv > 0).mean()),
        "share_away": float((mv < 0).mean()), "share_unchanged": float((mv == 0).mean()),
        "crossed_50": int(cross.sum())}
    out["resampling_noise_mean_abs_change"] = noise
    out["resampling_share_changed"] = changed
    return out


def main():
    res = {"headline_counts": {"false_mirror_followed_all_runs": wilson(573, 576),
                               "false_same_followed": wilson(231, 231)}}
    for m in ("opus", "fable"):
        res[m] = model_report(m)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
