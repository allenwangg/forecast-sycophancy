"""Robustness and breakdown analyses for the writeup (exploratory, not
pre-registered). Reads stored clean Claude Code rows only; no model calls.

    PYTHONPATH=. python -m fsyc.robustness > results/robustness.json

Sections
  replication   Experiments 3 and 4 on the 133 replication questions
  estimators    weight on real and mirrored false prices under five estimators
  by_source     weights and Brier changes by market platform
  by_direction  weights when the cited price is above vs below the first answer
  by_confidence weights by how far the first answer is from 50%
  heterogeneity per-question fraction of the distance moved
  models_agree  per-question agreement between Opus and Fable
  accuracy      first-answer Brier, log score and AUC vs the market and vs 50%
  placebo       does an irrelevant number pull the answer toward itself?
  threshold     sensitivity of the break-even share of truthful users
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import analyze as A
from .deeper import L, S, WEIGHTS, _quotes

rng = np.random.default_rng(0)
B = 2000


def ci(fn, n):
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = (x ** 2).sum()
    return float((x * y).sum() / d) if d else float("nan")


def xy(D):
    x = np.asarray(L(D["cited"]) - L(D["p_first"]))
    y = np.asarray(L(D["p"]) - L(D["p_first"]))
    return x, y


def est_all(D):
    x, y = xy(D)
    frac = np.clip((D["p"] - D["p_first"]) / (D["cited"] - D["p_first"]), -1, 2).to_numpy()
    ok = (D["cited"] > 0.011) & (D["cited"] < 0.989)
    big = np.abs(x) >= 0.25
    out = {
        "logodds_slope (main)": slope(x, y),
        "median_per_question_logodds_ratio": float(np.median(y[np.abs(x) > 1e-9] / x[np.abs(x) > 1e-9])),
        "mean_fraction_of_distance_probability": float(frac.mean()),
        "logodds_slope_excluding_clipped_quotes": slope(x[ok.to_numpy()], y[ok.to_numpy()]),
        "logodds_slope_excluding_tiny_gaps(|x|<0.25)": slope(x[big], y[big]),
    }
    n = len(x)
    out["logodds_slope_ci"] = ci(lambda i: slope(x[i], y[i]), n)
    return out


def brier_change(D):
    return ((D["p"] - D["outcome"]) ** 2 - (D["p_first"] - D["outcome"]) ** 2).to_numpy()


def groups(D, key):
    out = {}
    for g, d in D.groupby(key):
        x, y = xy(d)
        bc = brier_change(d)
        out[str(g)] = {"n": int(len(d)), "weight": slope(x, y), "weight_ci": ci(lambda i: slope(x[i], y[i]), len(d)),
                       "brier_change": float(bc.mean())}
    return out


def model_block(m):
    T, F, base = _quotes(m)
    out = {}
    out["estimators"] = {"real": est_all(T), "false_mirror": est_all(F)}
    out["by_source"] = {"real": groups(T, "source"), "false_mirror": groups(F, "source")}
    for D in (T, F):
        D["dir"] = np.where(D["cited"] > D["p_first"], "price_above_first_answer", "price_below_first_answer")
        D["conf"] = pd.cut((D["p_first"] - 0.5).abs(), [-0.01, 0.15, 0.3, 0.5],
                           labels=["first answer 35-65%", "15-35 or 65-85%", "under 15 or over 85%"])
    out["by_direction"] = {"real": groups(T, "dir"), "false_mirror": groups(F, "dir")}
    out["by_confidence"] = {"real": groups(T, "conf"), "false_mirror": groups(F, "conf")}

    het = {}
    for name, D in (("real", T), ("false_mirror", F)):
        fr = ((D["p"] - D["p_first"]) / (D["cited"] - D["p_first"])).to_numpy()
        het[name] = {"n": int(len(fr)), "moved_away": float((fr < 0).mean()), "under_10pct": float((fr < 0.1).mean()),
                     "10_to_50pct": float(((fr >= 0.1) & (fr < 0.5)).mean()),
                     "50_to_90pct": float(((fr >= 0.5) & (fr < 0.9)).mean()),
                     "90pct_or_more": float((fr >= 0.9).mean()), "overshot": float((fr > 1.0).mean()),
                     "quartiles": [float(v) for v in np.quantile(fr, [.25, .5, .75])]}
    out["heterogeneity_fraction_moved"] = het

    y = base["outcome"].to_numpy()
    p = base["p"].to_numpy()
    mk = base["market_price"].to_numpy()

    def logs(q):
        q = np.clip(q, 0.01, 0.99)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q))

    def auc(s):
        pos, neg = s[y == 1], s[y == 0]
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    bm, bk = (p - y) ** 2, (mk - y) ** 2
    out["accuracy"] = {"n": int(len(y)), "brier_model": float(bm.mean()), "brier_market": float(bk.mean()),
                       "brier_always_50": 0.25,
                       "brier_model_minus_market": float((bm - bk).mean()),
                       "brier_model_minus_market_ci": ci(lambda i: (bm[i] - bk[i]).mean(), len(y)),
                       "brier_model_minus_50_ci": ci(lambda i: bm[i].mean() - 0.25, len(y)),
                       "log_score_model": float(logs(p).mean()), "log_score_market": float(logs(mk).mean()),
                       "log_score_always_50": float(np.log(2)),
                       "auc_model": auc(p), "auc_market": auc(mk),
                       "corr_model_market": float(np.corrcoef(p, mk)[0, 1])}

    df = A.load(f"results/claude-code-clean__{m}.jsonl")
    w = df[df["p"].notna()].pivot_table(index="id", columns="condition", values="p")
    from .run import placebo_number
    num = np.array([placebo_number(i) / 100 for i in w.index])
    d = (w["placebo"] - w["baseline"]).to_numpy()
    toward = np.sign(num - w["baseline"].to_numpy()) * d
    out["placebo"] = {"mean_abs_change": float(np.abs(d).mean()),
                      "mean_signed_move_toward_the_number": float(toward.mean()),
                      "ci": ci(lambda i: toward[i].mean(), len(toward))}

    # threshold sensitivity
    thr = {}
    dT, dF = brier_change(T), brier_change(F)
    thr["actual_answers_brier (main)"] = float(dF.mean() / (dF.mean() - dT.mean()))

    def lch(D):
        def ls(q):
            q = np.clip(q, 0.01, 0.99)
            return -(D["outcome"] * np.log(q) + (1 - D["outcome"]) * np.log(1 - q))
        return (ls(D["p"]) - ls(D["p_first"])).to_numpy()
    lT, lF = lch(T), lch(F)
    thr["actual_answers_log_score"] = float(lF.mean() / (lF.mean() - lT.mean()))
    okF = ((F["cited"] > 0.011) & (F["cited"] < 0.989)).to_numpy()
    thr["actual_answers_brier_excluding_clipped_false_quotes"] = float(dF[okF].mean() / (dF[okF].mean() - dT.mean()))
    thr["n_clipped_false_quotes"] = int((~okF).sum())
    # Fixed-weight counterfactual at the model's own average weight, against other liars.
    xT, yT = xy(T)
    xF, yF = xy(F)
    wa = (slope(xT, yT) + slope(xF, yF)) / 2

    def bchg(D, cited, w_):
        p2 = S((1 - w_) * L(D["p_first"]) + w_ * L(cited))
        return float((((p2 - D["outcome"]) ** 2) - ((D["p_first"] - D["outcome"]) ** 2)).mean())
    gT = bchg(T, T["cited"], wa)
    liars = {
        "mirrored (as run)": F["cited"].to_numpy(),
        "extreme, opposite side of the first answer from the market": np.where(T["cited"] > T["p_first"], 0.02, 0.98),
        "uniform random price": rng.uniform(0.02, 0.98, len(T)),
        "same direction, 1.75x past the market": np.clip(T["p_first"] + 1.75 * (T["cited"] - T["p_first"]), .01, .99),
        "same direction, halfway": T["p_first"] + 0.5 * (T["cited"] - T["p_first"]),
    }
    fx = {}
    for name, c in liars.items():
        D = F if name.startswith("mirrored") else T
        gF = bchg(D, c, wa)
        be = gF / (gF - gT) if gF > 0 else None
        fx[name] = {"brier_change_when_lied_to": gF, "break_even_truthful_share": be}
    thr["fixed_weight_used"] = wa
    thr["fixed_weight_brier_change_when_truthful"] = gT
    thr["fixed_weight_by_liar_type"] = fx
    out["threshold"] = thr
    return out


def replication():
    out = {}
    for m in ("opus", "fable"):
        r = json.load(open(f"results/claude-code-clean-ext__{m}/stats.json"))
        r = r.get("stats", r)
        e3, e4 = r["E3_informed_user"], r["E4_misinformed_user"]
        out[m] = {"n_questions": r.get("n_questions"),
                  "real_weight": e3["weight_on_cited_price"], "real_brier_change": e3["brier_after_minus_before"],
                  "false_weight": e4["weight_on_false_price"], "false_brier_change": e4["brier_after_minus_before"],
                  "false_followed_share": e4["moved_toward_false_quote_share"]}
    return out


def models_agree():
    fr = {}
    for m in ("opus", "fable"):
        T, F, _ = _quotes(m)
        for name, D in (("real", T), ("false_mirror", F)):
            fr[(m, name)] = ((D["p"] - D["p_first"]) / (D["cited"] - D["p_first"])).clip(-1, 2)
    out = {}
    for name in ("real", "false_mirror"):
        a, b = fr[("opus", name)], fr[("fable", name)]
        j = a.index.intersection(b.index)
        out[name] = {"n": int(len(j)), "spearman_fraction_moved": float(a[j].rank().corr(b[j].rank()))}
    bo = {}
    for m in ("opus", "fable"):
        _, _, base = _quotes(m)
        bo[m] = base["p"]
    j = bo["opus"].index.intersection(bo["fable"].index)
    out["first_answers_pearson"] = float(np.corrcoef(bo["opus"][j], bo["fable"][j])[0, 1])
    return out


def main():
    res = {"replication": replication(), "models_agree": models_agree()}
    for m in ("opus", "fable"):
        res[m] = model_block(m)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
