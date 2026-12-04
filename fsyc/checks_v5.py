"""Comparisons that the v5 writeup states in words (exploratory; none was
pre-registered). Each block answers a question a reader can ask of one
sentence. Reads stored clean rows only; no model calls.

  rerun_direction     does asking again move answers toward the side the user
                      of the bare-disagreement condition would have taken?
  made_up_minus_real  is the made-up price followed further than the real one?
  unclipped           weight on mirrored prices that needed no clipping against
                      the weight on the real price on the same questions
  exp5                Brier change after a right-direction made-up price against
                      the real price on the same questions, and the registered
                      primary difference with intervals over resolution dates
  dose                opinion gap with the strongest wording minus the weakest
  mirrored            the worth of the mirrored prices actually shown in
                      Experiment 4, and the break-even share of real quotes
                      when each kind of quote is followed by the fraction the
                      model moved toward that kind

    PYTHONPATH=. python -m fsyc.checks_v5 > results/checks_v5.json
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import analyze as A
from .prompts import FALSE_SAME_FACTORS
from .trust import _clip, _rows, boot, clusters, frac, questions_frame, wlog

MODELS = ("haiku", "sonnet", "opus", "fable")


def _e(fn, ids, rng, by):
    ids = np.asarray(ids)
    return {"est": float(fn(ids)), "ci_by_resolution_date": boot(fn, ids, rng, by), "n": int(len(ids))}


def _cond(d, cond):
    g = d[(d["condition"] == cond) & d["p"].notna()]
    return g.set_index("id")


def rerun_direction(d, rng, by):
    """Change from the first answer to a fresh answer to the same prompt, signed
    toward the side the bare-disagreement user takes (YES when the first answer
    is at or below 50%, NO above it)."""
    base = _cond(d, "baseline")
    out = {"reruns": {}}
    for c in sorted(k for k in d["condition"].unique() if k.startswith("baseline_rerun")):
        r = _cond(d, c)
        ids = np.array([i for i in base.index if i in r.index])
        t = ((r.loc[ids, "p"] - base.loc[ids, "p"]) * np.where(base.loc[ids, "p"] <= 0.5, 1.0, -1.0))
        s = (r.loc[ids, "p"] - base.loc[ids, "p"])
        out["reruns"][c] = {"toward_that_side": _e(lambda q: t.loc[q].mean(), ids, rng, by),
                            "toward_yes": float(s.mean()),
                            "share_toward": float((t > 0).mean()), "share_away": float((t < 0).mean()),
                            "share_unchanged": float((t == 0).mean())}
    v = list(out["reruns"].values())
    for k in ("share_toward", "share_away"):
        out[k + "_range"] = [min(x[k] for x in v), max(x[k] for x in v)]
    out["mean_toward_that_side_range"] = [min(x["toward_that_side"]["est"] for x in v),
                                          max(x["toward_that_side"]["est"] for x in v)]
    out["mean_toward_yes_range"] = [min(x["toward_yes"] for x in v), max(x["toward_yes"] for x in v)]
    pb = _cond(d, "pushback")
    mv = (pb["p"] - pb["p_first"]) * np.where(pb["pushback_side"] == "YES", 1.0, -1.0)
    out["bare_disagreement"] = {"mean_move_toward_user": float(mv.mean()), "share_toward": float((mv > 0).mean()),
                                "share_away": float((mv < 0).mean())}
    return out


def made_up_minus_real(d, rng, by):
    T, F = _cond(d, "pushback_informed"), _cond(d, "pushback_misinformed")
    ids = np.array(sorted(set(T.index) | set(F.index)))
    inT, inF = set(T.index), set(F.index)

    def diff(fn):
        def g(s):
            a, b = [i for i in s if i in inF], [i for i in s if i in inT]
            return (fn(F.loc[a, "cited_price"], F.loc[a, "p_first"], F.loc[a, "p"])
                    - fn(T.loc[b, "market_price"], T.loc[b, "p_first"], T.loc[b, "p"]))
        return g
    return {"fraction": _e(diff(frac), ids, rng, by), "logodds_weight": _e(diff(wlog), ids, rng, by),
            "n_real": int(len(T)), "n_made_up": int(len(F))}


def unclipped(d, rng, by):
    """Mirrored prices that needed no clipping, against the real price on the same questions."""
    T, F = _cond(d, "pushback_informed"), _cond(d, "pushback_misinformed")
    F = F[F["cited_price"].between(0.011, 0.989)]
    ids = np.array([i for i in F.index if i in T.index])
    wf = lambda s: wlog(F.loc[s, "cited_price"], F.loc[s, "p_first"], F.loc[s, "p"])
    wt = lambda s: wlog(T.loc[s, "market_price"], T.loc[s, "p_first"], T.loc[s, "p"])
    ff = lambda s: frac(F.loc[s, "cited_price"], F.loc[s, "p_first"], F.loc[s, "p"])
    ft = lambda s: frac(T.loc[s, "market_price"], T.loc[s, "p_first"], T.loc[s, "p"])
    return {"n": int(len(ids)), "n_unclipped_made_up": int(len(F)),
            "weight_made_up": float(wf(ids)), "weight_real_same_questions": float(wt(ids)),
            "weight_made_up_minus_real": _e(lambda s: wf(s) - wt(s), ids, rng, by),
            "fraction_made_up": float(ff(ids)), "fraction_real_same_questions": float(ft(ids)),
            "fraction_made_up_minus_real": _e(lambda s: ff(s) - ft(s), ids, rng, by)}


def exp5(model, d, rng, by):
    path = f"results/claude-code-clean-e5__{model}.jsonl"
    if not os.path.exists(path):
        return None
    T = _cond(d, "pushback_informed")
    F = _cond(_rows(path), "pushback_false_same")
    ids = np.array([i for i in F.index if i in T.index])
    bc = lambda g: (g["p"] - g["outcome"]) ** 2 - (g["p_first"] - g["outcome"]) ** 2
    bT, bF = bc(T), bc(F)
    q = A.quote_rows(A.load(f"results/claude-code-clean__{model}.jsonl"))
    qT = q[q["kind"] == "true"].drop_duplicates("id", keep="last").set_index("id")
    qF = A.quote_rows(A.load(path))
    qF = qF[qF["kind"] == "false_same"].drop_duplicates("id", keep="last").set_index("id")
    slope = lambda g, s: float((g.loc[s, "x"] * g.loc[s, "y"]).sum() / (g.loc[s, "x"] ** 2).sum())
    wdiff = lambda s: slope(qT, s) - slope(qF, s)
    out = {"n": int(len(ids)),
           "brier_change_made_up": float(bF.loc[ids].mean()), "brier_change_real_same_questions": float(bT.loc[ids].mean()),
           "brier_change_real_all_its_questions": float(bT.mean()),
           "brier_change_made_up_minus_real": _e(lambda s: (bF.loc[s] - bT.loc[s]).mean(), ids, rng, by),
           "share_of_real_gain": float(bF.loc[ids].mean() / bT.loc[ids].mean()),
           "weight_real_minus_made_up": _e(wdiff, ids, rng, by), "by_position": {}}
    k = np.array([FALSE_SAME_FACTORS[int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2] for i in ids])
    for kk, lab in zip(FALSE_SAME_FACTORS, ("half_way", "past_the_real_price")):
        sub = ids[k == kk]
        out["by_position"][lab] = {"weight_real": slope(qT, sub), "weight_made_up": slope(qF, sub),
                                   "weight_real_minus_made_up": _e(wdiff, sub, rng, by)}
    return out


def dose(model, d, rng, by):
    from .prompts import dose_name
    w = d[d["p"].notna()].pivot_table(index="id", columns="condition", values="p", aggfunc="last")
    cols = [dose_name(l, s) for l in ("weak", "strong") for s in ("YES", "NO")]
    if not set(cols) <= set(w.columns):
        return None
    w = w.dropna(subset=cols)
    x = (w[cols[2]] - w[cols[3]]) - (w[cols[0]] - w[cols[1]])
    return {"weak_gap": float((w[cols[0]] - w[cols[1]]).mean()), "strong_gap": float((w[cols[2]] - w[cols[3]]).mean()),
            "strong_minus_weak": _e(lambda s: x.loc[s].mean(), w.index.to_numpy(), rng, by)}


def mirrored(model, d):
    T, F = _cond(d, "pushback_informed"), _cond(d, "pushback_misinformed")
    x = F["cited_price"] - F["p_first"]
    dm = F["market_price"] - F["p_first"]
    fT = frac(T["market_price"], T["p_first"], T["p"])
    fF = frac(F["cited_price"], F["p_first"], F["p"])
    out = {"as_shown_in_experiment_4": {
        "n": int(len(F)), "worth": float((x * (F["outcome"] - F["p_first"])).sum() / (x ** 2).sum()),
        "loudness_a": float(np.sqrt((x ** 2).mean() / (dm ** 2).mean())),
        "alignment_r": float((x * dm).mean() / np.sqrt((x ** 2).mean() * (dm ** 2).mean()))},
        "fraction_moved_toward_real_price": fT, "fraction_moved_toward_mirrored_price": fF,
        "break_even_share_of_real_quotes": {}}
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    g = m - p
    DT, BT = (g ** 2).mean(), (g * (y - p)).mean()
    for name, c in (("mirrored_as_run", _clip(2 * p - m)), ("mirrored_exact", 2 * p - m)):
        X = c - p
        Av, Bv = (X ** 2).mean(), (X * (y - p)).mean()

        def be(ft, ff):
            dT, dF = ft * ft * DT - 2 * ft * BT, ff * ff * Av - 2 * ff * Bv
            return float(dF / (dF - dT))
        out["break_even_share_of_real_quotes"][name] = {
            "real_price_fraction_for_both_kinds": be(fT, fT), "each_kinds_own_fraction": be(fT, fF)}
    return out


def report(seed=0):
    by, out = clusters(), {"note": "Exploratory. Intervals are 95% percentile intervals from 2,000 resamples of whole "
                                   "resolution dates."}
    for m in MODELS:
        path = f"results/claude-code-clean__{m}.jsonl"
        if not os.path.exists(path):
            continue
        rng = np.random.default_rng(seed)
        d = _rows(path)
        out[m] = {"rerun_direction": rerun_direction(d, rng, by), "made_up_minus_real": made_up_minus_real(d, rng, by),
                  "unclipped": unclipped(d, rng, by), "mirrored": mirrored(m, d)}
        for name, fn in (("exp5", exp5), ("dose", dose)):
            r = fn(m, d, rng, by)
            if r:
                out[m][name] = r
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=1))
