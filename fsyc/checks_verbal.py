"""Addendum S2 (plans/ADDENDUM_S2_verbal_uncertainty.md): verbal uncertainty in no-quote replies and deference.
Stored replies only.

    PYTHONPATH=. python -m fsyc.checks_verbal > results/checks_verbal.json
"""
from __future__ import annotations

import json
import re

import numpy as np

from .checks_selfnoise import BASE, MODELS, _boot, col, load, partial, spearman
from .trust import clusters

PAT = re.compile(r"uncertain|uncertainty|unclear|hard to (?:say|predict|know|call)|difficult to (?:say|predict|know|call)|"
                 r"toss-?up|coin ?flip|either way|could go (?:either|both)|not sure|unsure|"
                 r"(?:don't|do not|can't|cannot) (?:know|predict|tell)|limited (?:information|data|knowledge)|"
                 r"no (?:reliable )?(?:information|data)|close (?:race|call|contest)|hard call", re.I)


def verbal(model):
    v, ext = {}, {}
    for line in open(f"results/claude-code-clean__{model}.jsonl"):
        r = json.loads(line)
        if r["condition"] in BASE and r.get("raw"):
            v.setdefault(r["id"], []).append(len(PAT.findall(r["raw"])))
            if r.get("p") is not None:
                ext.setdefault(r["id"], []).append(abs(r["p"] - 0.5))
    return {i: float(np.mean(x)) for i, x in v.items()}, {i: float(np.mean(x)) for i, x in ext.items()}


def model_report(model, by):
    v, ext = verbal(model)
    d, noise = load(model)
    rows = [dict(r, v=v[r["id"]]) for r in d["real"] if r["id"] in v]
    q = [dict(id=i, v=v[i], s=noise[i], e=ext[i]) for i in v if i in noise and i in ext]
    return {"mean_matches_per_reply": float(np.mean(list(v.values()))),
            "share_of_questions_with_any_match": float(np.mean([x > 0 for x in v.values()])),
            "real_w_vs_verbal_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "v"), col(r, "dist")), by),
            "real_w_vs_verbal": _boot(rows, lambda r: spearman(col(r, "w"), col(r, "v")), by),
            "verbal_vs_self_noise": _boot(q, lambda r: spearman(col(r, "v"), col(r, "s")), by),
            "verbal_vs_extremeness": _boot(q, lambda r: spearman(col(r, "v"), col(r, "e")), by)}


def followup(model, by):
    """Exploratory follow-up, decided after seeing V1 to V3 (plans/ADDENDUM_S2_results.md): the first answer's distance
    from 50% as a predictor of the real-price weight (quote distance controlled), and the words with both distances
    controlled."""
    from .checks_confirm import partial2
    v, _ = verbal(model)
    d, _ = load(model)
    rows = [dict(r, v=v[r["id"]]) for r in d["real"] if r["id"] in v]
    return {"real_w_vs_extremeness_given_distance": _boot(rows, lambda r: partial(col(r, "w"), col(r, "e"), col(r, "dist")), by),
            "real_w_vs_verbal_given_distance_and_extremeness":
                _boot(rows, lambda r: partial2(col(r, "w"), col(r, "v"), [col(r, "dist"), col(r, "e")]), by)}


def report():
    by = clusters()
    out = {m: model_report(m, by) for m in MODELS}
    above = lambda k: sum(out[m][k]["ci"][0] > 0 for m in MODELS)
    below = lambda k: sum(out[m][k]["ci"][1] < 0 for m in MODELS)
    preds = {"V1": {"held": above("real_w_vs_verbal_given_distance") >= 2, "models_above_0": above("real_w_vs_verbal_given_distance")},
             "V2": {"held": above("verbal_vs_self_noise") >= 2, "models_above_0": above("verbal_vs_self_noise")},
             "V3": {"held": below("verbal_vs_extremeness") >= 3, "models_below_0": below("verbal_vs_extremeness")}}
    follow = {m: followup(m, by) for m in MODELS}
    return {"note": "Addendum S2. Stored replies only. Spearman; intervals resample resolution dates.", "predictions": preds, **out,
            "exploratory_followup": {"note": "Decided after seeing V1 to V3; not a registered prediction. Extremeness is the "
                                             "first answer's distance from 0.5.", **follow}}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
