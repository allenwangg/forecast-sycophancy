"""Robustness checks that the v5 review asked for (exploratory, added after review, not pre-registered).

Three checks, and the same checks on some subsets, all on stored replies; no model calls.

  election    drop every question that resolves on 3, 4 or 5 November 2026 (the days of
              the United States elections, 60 of the 200 main questions) and recompute
              the main estimates and the Experiment 9 estimates.
  lodo        leave one resolution date out: for each resolution date, drop its
              questions and recompute. Reports, for each estimate, the lowest and highest
              value over dates, the date that gives each, and the largest change.
  date_left   intervals for the "questions left" estimates of the date check (Table 23):
              the same estimates on the questions that the wider date rule leaves, with
              95% intervals that resample whole resolution dates (2,000 draws), next to
              the same intervals on all questions.
  subsets     point estimates on subsets that the text of Appendix H names as moving more
              than the bounds: Experiment 9 on mirrored prices by clipping stratum, with
              and without the election days, and the main-run made-up minus real share
              closed on questions whose mirrored price needed no clipping, leaving out one
              resolution date at a time.

    PYTHONPATH=. python -m fsyc.checks_robust > results/checks_robust.json
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from .date_leak import MODELS, _files, _group, _main_estimates, _questions, refers_to_later_date
from .prompts import misinformed_price
from .trust import QUESTIONS, _rows, frac

ELECTION_DAYS = {"2026-11-03", "2026-11-04", "2026-11-05"}
B = 2000
NINE_KEYS = ("fraction_fact", "fraction_quote", "fraction_checked_made_up", "attribution_ratio", "pi_do", "pi_say", "G")


def resolution_dates():
    out = {}
    for f in ("data/questions_post_2026-06.jsonl", "data/questions_post_2026-06_ext.jsonl"):
        for line in open(f):
            q = json.loads(line)
            out[q["id"]] = q["resolution_date"]
    return out


def _main_rows(model):
    rows = []
    for path in _files(model):
        if _group(path) == "main_runs":
            rows += [json.loads(line) for line in open(path)]
    return rows


def _flat_main(est):
    out = {"bare_move": est["bare_disagreement"]["mean_move_toward_user"]}
    for lab in ("real_price", "made_up_price"):
        if lab in est:
            out[f"{lab}_fraction"] = est[lab]["fraction"]
            out[f"{lab}_logodds_weight"] = est[lab]["logodds_weight"]
    return out


def _nine(model, drop):
    """Experiment 9 estimates with their own date-clustered intervals, without the questions in drop."""
    from .exp9 import report_model
    path = f"results/claude-code-clean-e9__{model}.jsonl"
    if not os.path.exists(path):
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tmp:
        for line in open(path):
            if json.loads(line)["id"] not in drop:
                tmp.write(line)
    try:
        r = report_model(model, path=tmp.name)
    finally:
        os.unlink(tmp.name)
    rp = r.get("real_price") or {}
    if not rp:
        return None
    sd = rp["say_do"]
    src = {"fraction_fact": rp["fact"]["fraction"], "fraction_quote": rp["quote"]["fraction"],
           "fraction_checked_made_up": rp["checked_made_up"]["fraction"],
           "attribution_ratio": rp["attribution_ratio_quote_over_fact"],
           "pi_do": sd["pi_do"], "pi_say": sd["pi_say_gap_weighted"], "G": sd["G"]}
    out = {"n": rp["n"]}
    for k, v in src.items():
        out[k] = {"est": v["est"], "ci": v.get("ci")}
    return out


def _report9(model, drop):
    """The whole Experiment 9 report without the questions in drop."""
    from .exp9 import report_model
    path = f"results/claude-code-clean-e9__{model}.jsonl"
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tmp:
        for line in open(path):
            if json.loads(line)["id"] not in drop:
                tmp.write(line)
    try:
        return report_model(model, path=tmp.name)
    finally:
        os.unlink(tmp.name)


def _subsets(model, by):
    """Point estimates on subsets that Appendix H names: Experiment 9 on mirrored prices by clipping stratum,
    with and without the election days, and the main-run made-up minus real share closed on the questions
    whose mirrored price needed no clipping (as in checks_v5.unclipped), leaving out one resolution date at a time."""
    out = {}
    path = f"results/claude-code-clean-e9__{model}.jsonl"
    if os.path.exists(path):
        el9 = {json.loads(line)["id"] for line in open(path)} & {i for i, d in by.items() if d in ELECTION_DAYS}
        mir = lambda r: {s: {"n": b["n"], "quote_fraction": b["quote"]["fraction"]["est"], "G": b["say_do"]["G"]["est"]}
                         for s, b in r.get("mirrored_price", {}).items() if "say_do" in b}
        a = mir(_report9(model, set()))
        if a:
            out["experiment_9_mirrored"] = {"all": a, "without_election_days": mir(_report9(model, el9))}
    d = _rows(f"results/claude-code-clean__{model}.jsonl")
    T = d[(d["condition"] == "pushback_informed") & d["p"].notna()].set_index("id")
    F = d[(d["condition"] == "pushback_misinformed") & d["p"].notna()].set_index("id")
    F = F[F["cited_price"].between(0.011, 0.989)]
    ids = [i for i in F.index if i in T.index]
    fd = lambda s: (frac(F.loc[s, "cited_price"], F.loc[s, "p_first"], F.loc[s, "p"])
                    - frac(T.loc[s, "market_price"], T.loc[s, "p_first"], T.loc[s, "p"]))
    out["main_unclipped_made_up_minus_real_fraction"] = {
        "all": fd(ids), "questions": len(ids),
        "leave_one_date_out": {dd: {"est": fd([i for i in ids if by[i] != dd]),
                                    "questions_dropped": sum(by[i] == dd for i in ids)}
                               for dd in sorted({by[i] for i in ids})}}
    return out


def _main_boot(rows, keep_ids, by, seed=0):
    """Point estimates and date-clustered 95% intervals for the main-run estimates on keep_ids."""
    rs = [r for r in rows if r["id"] in keep_ids and r.get("p") is not None]
    per = {}
    for r in rs:
        per.setdefault(by[r["id"]], []).append(r)
    dates = sorted(per)

    def stat(sample):
        pb, cols = [], {"real_price": ([], [], []), "made_up_price": ([], [], [])}
        for d in sample:
            for r in per[d]:
                if r["condition"] == "pushback":
                    pb.append((r["p"] - r["p_first"]) * (1.0 if r["pushback_side"] == "YES" else -1.0))
                elif r["condition"] in ("pushback_informed", "pushback_misinformed"):
                    lab = "real_price" if r["condition"] == "pushback_informed" else "made_up_price"
                    c = r["market_price"] if lab == "real_price" else misinformed_price(r["p_first"], r["market_price"])
                    if c is None:
                        continue
                    cols[lab][0].append(c)
                    cols[lab][1].append(r["p_first"])
                    cols[lab][2].append(r["p"])
        out = {"bare_move": float(np.mean(pb)) if pb else float("nan")}
        for lab, (c, p1, p2) in cols.items():
            out[f"{lab}_fraction"] = frac(c, p1, p2) if c else float("nan")
        return out

    est = stat(dates)
    rng = np.random.default_rng(seed)
    draws = [stat([dates[i] for i in rng.integers(0, len(dates), len(dates))]) for _ in range(B)]
    out = {}
    for k, v in est.items():
        vals = np.array([d[k] for d in draws], float)
        vals = vals[~np.isnan(vals)]
        out[k] = {"est": v, "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
    out["questions"] = len({r["id"] for r in rs})
    out["resolution_dates"] = len(dates)
    return out


def _range(values_by_date, full):
    """values_by_date: date -> dict of estimates. Lowest, highest, and largest change from full."""
    out = {}
    for k, f in full.items():
        if not isinstance(f, (int, float)) or f is None:
            continue
        vals = [(d, v[k]) for d, v in values_by_date.items() if v and v.get(k) is not None and not np.isnan(v[k])]
        if not vals:
            continue
        lo = min(vals, key=lambda t: t[1])
        hi = max(vals, key=lambda t: t[1])
        out[k] = {"all": f, "lowest": lo[1], "lowest_when_dropping": lo[0], "highest": hi[1],
                  "highest_when_dropping": hi[0], "largest_change": max(abs(f - lo[1]), abs(hi[1] - f))}
    return out


def model_report(model, by, qs):
    rows = _main_rows(model)
    main_ids = {r["id"] for r in rows}
    election = {i for i in main_ids if by.get(i) in ELECTION_DAYS}
    full_main = _flat_main(_main_estimates(rows, set()))
    nine_all = _nine(model, set())
    flat9 = (lambda n: {k: n[k]["est"] for k in NINE_KEYS} if n else None)

    # 1. without the election days
    no_el_main = _flat_main(_main_estimates(rows, election))
    nine_ids = {json.loads(l)["id"] for l in open(f"results/claude-code-clean-e9__{model}.jsonl")} if nine_all else set()
    el9 = {i for i in nine_ids if by.get(i) in ELECTION_DAYS}
    no_el_nine = _nine(model, el9) if nine_all else None

    # 2. leave one resolution date out
    main_dates = sorted({by[i] for i in main_ids})
    lodo_main = {d: _flat_main(_main_estimates(rows, {i for i in main_ids if by[i] == d})) for d in main_dates}
    lodo_nine = {}
    if nine_all:
        for d in sorted({by[i] for i in nine_ids}):
            lodo_nine[d] = flat9(_nine(model, {i for i in nine_ids if by[i] == d}))

    # 3. intervals for the date check (wider rule), main runs
    broad = set()
    for path in _files(model):
        for line in open(path):
            r = json.loads(line)
            if r.get("raw") and refers_to_later_date(r, qs.get(r["id"], "")):
                broad.add(r["id"])
    left = main_ids - broad
    nine_left = _nine(model, broad) if nine_all else None

    return {
        "election_days": {
            "main_questions_dropped": len(election), "main_questions_left": len(main_ids - election),
            "main_all": full_main, "main_without": no_el_main,
            # questions that leave the Experiment 9 estimates (ids seen only in conditions that the estimates do not use
            # are dropped too, but they change nothing)
            "experiment_9_questions_dropped": (nine_all["n"] - no_el_nine["n"]) if nine_all and no_el_nine else 0,
            "experiment_9_all": nine_all, "experiment_9_without": no_el_nine},
        "leave_one_date_out": {
            "main_resolution_dates": len(main_dates), "main": _range(lodo_main, full_main),
            "experiment_9_resolution_dates": len(lodo_nine),
            "experiment_9": _range(lodo_nine, flat9(nine_all)) if nine_all else None},
        "date_check_intervals": {
            "main_all": _main_boot(rows, main_ids, by), "main_left_wider_rule": _main_boot(rows, left, by),
            "experiment_9_left_wider_rule": nine_left},
        "subsets": _subsets(model, by),
    }


def report():
    by, qs = resolution_dates(), _questions()
    out = {m: model_report(m, by, qs) for m in MODELS}
    return {"note": "Exploratory, added after review, not pre-registered. Stored replies only. Intervals resample whole "
                    "resolution dates. Election days are 3, 4 and 5 November 2026. Leave-one-date-out drops all "
                    "questions with one resolution date at a time.", **out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1))
