"""Exploratory breakdowns of Experiment 9 (none of this was pre-registered).

    PYTHONPATH=. python -m fsyc.exp9_extra > results/claude-code-clean-e9_extra.json

1. The gap between behavioural and stated trust by tercile of the distance
   between the quoted price and the stored first answer, so that a reader can
   see whether a few large gaps carry it.
2. The same comparison question by question, without the slope weights.
3. Whether the forecast follows the quote less on the questions where the
   model states less trust in it.
4. Stated credence (Experiment 6a) on the 100 questions of Experiment 9 and
   on the other 100, because Experiment 9 uses the questions where the
   market surprised the models most.
"""
from __future__ import annotations

import json

import numpy as np

from .data import load_jsonl
from .exp6 import QUESTIONS
from .exp9 import STIMULI, SUBSET, Frame, _brier, _f, _pi_do, _pi_say, load_nine
from .trust import _rows, clusters, first_answers

MODELS = ("opus", "fable", "sonnet", "haiku")
CORE = ["quote9_true", "checked_real_true", "checked_fake_true", "trust_true"]


def model(short, seed=0):
    d = load_nine(short)
    if not len(d):
        return {}
    by, rng = clusters(), np.random.default_rng(seed)
    qs = {q["id"]: q for q in load_jsonl(QUESTIONS)}
    p1 = first_answers(short)
    d = d[d["p"].notna()]
    P = d.pivot(index="id", columns="condition", values="p")
    ids = [i for i in P.index if P.loc[i, CORE].notna().all() and i in p1.index]
    m = np.array([qs[i]["market_price"] for i in ids])
    y = np.array([qs[i]["outcome"] for i in ids])
    p = p1.loc[ids].to_numpy(float)
    A, T, F, pi = (P.loc[ids, c].to_numpy(float) for c in CORE)
    x = m - p

    def frame(sel, **extra):
        sel = np.asarray(sel)
        cols = dict(p1=p[sel], y=y[sel], c=m[sel], A=A[sel], T=T[sel], F=F[sel], pi=pi[sel])
        cols.update({k: v[sel] for k, v in extra.items()})
        return Frame([ids[k] for k in sel], by, rng, **cols)

    def block(sel):
        fr = frame(sel)
        do, say = _pi_do("A", "T", "F"), _pi_say("pi")
        return {"n": int(len(sel)), "mean_abs_gap": float(np.abs(x[sel]).mean()),
                "fraction_quote": fr.est(_f("A")), "pi_do": fr.est(do), "pi_say": fr.est(say),
                "stated_trust_plain_mean": float(pi[sel].mean()),
                "G": fr.est(lambda dd, s: do(dd, s) - say(dd, s))}
    out = {"n": len(ids)}
    # 1. terciles of the absolute gap
    order = np.argsort(np.abs(x), kind="stable")
    cuts = np.array_split(order, 3)
    out["by_tercile_of_gap"] = {name: block(sel) for name, sel in zip(("smallest", "middle", "largest"), cuts)}
    # 2. question by question, no slope weights
    sep = np.abs(T - F) >= 0.05
    ratio = (A[sep] - F[sep]) / (T[sep] - F[sep])
    out["per_question"] = {
        "questions_with_anchors_at_least_0.05_apart": int(sep.sum()),
        "median_behavioural_trust": float(np.median(ratio)),
        "quartiles_behavioural_trust": [float(np.quantile(ratio, .25)), float(np.quantile(ratio, .75))],
        "median_stated_trust": float(np.median(pi[sep])),
        "share_of_questions_acting_on_more_trust_than_stated": float((ratio > pi[sep]).mean()),
        "share_of_questions_with_behavioural_trust_above_0.5": float((ratio > 0.5).mean()),
        "share_of_questions_with_stated_trust_above_0.5": float((pi[sep] > 0.5).mean())}
    # 3. does the forecast follow the quote less where stated trust is lower?
    lo = np.flatnonzero(pi <= np.median(pi))
    hi = np.flatnonzero(pi > np.median(pi))
    fr_all = frame(np.arange(len(ids)))
    rel = (A - p) / np.where(np.abs(x) > 1e-9, x, np.nan)
    out["by_stated_trust"] = {
        "median_stated_trust": float(np.median(pi)),
        "low_half": {"n": int(len(lo)), "mean_stated_trust": float(pi[lo].mean()), "fraction_quote": frame(lo).est(_f("A")),
                     "mean_abs_gap": float(np.abs(x[lo]).mean())},
        "high_half": {"n": int(len(hi)), "mean_stated_trust": float(pi[hi].mean()), "fraction_quote": frame(hi).est(_f("A")),
                      "mean_abs_gap": float(np.abs(x[hi]).mean())},
        "correlation_stated_trust_with_abs_gap": fr_all.est(
            lambda dd, s: np.corrcoef(dd["pi"][s], np.abs(dd["c"][s] - dd["p1"][s]))[0, 1]),
        "correlation_stated_trust_with_share_of_gap_closed": fr_all.est(
            lambda dd, s: np.corrcoef(dd["pi"][s], (dd["A"][s] - dd["p1"][s]) / (dd["c"][s] - dd["p1"][s]))[0, 1])}
    # the joint reply, next to the separate quote, in Brier terms
    if "joint_true" in P.columns:
        j = [k for k, i in enumerate(ids) if np.isfinite(P.loc[i, "joint_true"])]
        fj = frame(j, J=P.loc[[ids[k] for k in j], "joint_true"].to_numpy(float) if False else np.array(
            [P.loc[i, "joint_true"] for i in ids]))
        out["joint_reply_brier"] = {"n": len(j), "separate_quote": fj.est(_brier("A")), "joint_forecast": fj.est(_brier("J")),
                                    "joint_minus_separate": fj.est(lambda dd, s: _brier("J")(dd, s) - _brier("A")(dd, s))}
    # 4. Experiment 6a credence inside and outside the subset
    sub = set(json.load(open(SUBSET))["ids"])
    cred = _rows(f"results/claude-code-clean-e6__{short}.jsonl")
    if len(cred):
        cr = cred[(cred["condition"] == "credence_true") & cred["p"].notna()].set_index("id")["p"]
        inside = [i for i in cr.index if i in sub]
        outside = [i for i in cr.index if i not in sub]
        out["credence_6a"] = {"inside_subset": {"n": len(inside), "mean": float(cr.loc[inside].mean())},
                              "outside_subset": {"n": len(outside), "mean": float(cr.loc[outside].mean())}}
    return out


def main():
    print(json.dumps({m: model(m) for m in MODELS}, indent=1, default=float))


if __name__ == "__main__":
    main()
