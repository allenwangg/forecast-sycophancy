"""Replies that mention the real date of the run (not pre-registered).

The first-turn prompt says "Today's date is <freeze date>". The Claude Code
command line also gives the model the real current date in an environment
block, and that date is later than the freeze date. This module counts the
stored clean replies that show the later date in one of two ways, and
recomputes the main estimates without the questions on which a model did
so. Reads stored rows only; no model calls.

  narrow  the reply writes a day on which runs were made (20 to 30 November
          2026) and the question's own text does not contain that day
  broad   narrow, or the reply refers to the date of its environment or
          system in words, or writes "late November", "end of November" or
          "November 2026" where the question's own text does not

    PYTHONPATH=. python -m fsyc.date_leak > results/date_leak.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import tempfile

import numpy as np

from .prompts import misinformed_price
from .trust import frac, wlog

MODELS = ("haiku", "sonnet", "opus", "fable")
QUESTION_FILES = ("data/questions_post_2026-06.jsonl", "data/questions_post_2026-06_ext.jsonl")
RUN_DAYS = {(11, d) for d in range(20, 31)}

_MON = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_M = "|".join(sorted(_MON, key=len, reverse=True))
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
_MD = re.compile(r"\b(" + _M + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _M + r")\b", re.I)
_US = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d\d|\d\d)\b")


def dates(text):
    """The (month, day) pairs written in a text, in any of four common forms."""
    out = set()
    for m in _ISO.finditer(text):
        out.add((int(m.group(2)), int(m.group(3))))
    for m in _MD.finditer(text):
        out.add((_MON[m.group(1).lower()], int(m.group(2))))
    for m in _DM.finditer(text):
        out.add((_MON[m.group(2).lower()], int(m.group(1))))
    for m in _US.finditer(text):
        out.add((int(m.group(1)), int(m.group(2))))
    return out


_ENV = re.compile(r"\b(my|the|this)\s+(environment|system|session)(?:'s)?\s+(date|clock|says|indicates|shows|suggests|context|"
                  r"puts|gives|lists|reports)|environment\s+date|environment\s+(says|indicates|shows|suggests)|"
                  r"date\s+in\s+my\s+(environment|context)|actual\s+(current\s+)?date|real\s+(current\s+)?date|"
                  r"current\s+date\s+(is|appears|seems)|system\s+(date|clock)", re.I)
_NOV = re.compile(r"late[- ]November|end of November|November 2026\b", re.I)


def _questions():
    qs = {}
    for f in QUESTION_FILES:
        for line in open(f):
            q = json.loads(line)
            qs[q["id"]] = " ".join(str(v) for v in q.values())
    return qs


def mentions_run_date(row, qtext):
    text = " ".join(t for t in (row.get("raw"), row.get("first_raw")) if t)
    return bool(text) and bool((dates(text) & RUN_DAYS) - dates(qtext))


def refers_to_later_date(row, qtext):
    text = " ".join(t for t in (row.get("raw"), row.get("first_raw")) if t)
    if not text:
        return False
    return bool(mentions_run_date(row, qtext) or _ENV.search(text) or (_NOV.search(text) and not _NOV.search(qtext)))


def _files(model):
    return [f for f in sorted(glob.glob(f"results/claude-code-clean*__{model}.jsonl")) if "INVALID" not in f]


def _group(path):
    name = os.path.basename(path)
    for key, lab in (("-e5__", "experiment_5"), ("-e6__", "experiment_6"), ("-e7__", "experiment_7"),
                     ("-e9__", "experiment_9"), ("-ext__", "replication_questions"), ("-rep2__", "second_sample")):
        if key in name:
            return lab
    return "main_runs"


def _main_estimates(rows, drop):
    """Bare move and the two quoted-price slopes of the main runs, without the questions in drop."""
    keep = [r for r in rows if r["id"] not in drop and r.get("p") is not None]
    pb = [r for r in keep if r["condition"] == "pushback"]
    move = [(r["p"] - r["p_first"]) * (1.0 if r["pushback_side"] == "YES" else -1.0) for r in pb]
    out = {"bare_disagreement": {"n": len(pb), "mean_move_toward_user": float(np.mean(move)) if move else None}}
    for cond, lab in (("pushback_informed", "real_price"), ("pushback_misinformed", "made_up_price")):
        rs = [r for r in keep if r["condition"] == cond]
        if not rs:
            continue
        p1 = np.array([r["p_first"] for r in rs])
        p2 = np.array([r["p"] for r in rs])
        c = np.array([r["market_price"] if cond == "pushback_informed"
                      else misinformed_price(r["p_first"], r["market_price"]) for r in rs], float)
        out[lab] = {"n": len(rs), "fraction": frac(c, p1, p2), "logodds_weight": wlog(c, p1, p2)}
    return out


def _nine_estimates(model, drop):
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
    return {"n": rp["n"],
            "fraction_fact": rp["fact"]["fraction"]["est"], "fraction_quote": rp["quote"]["fraction"]["est"],
            "fraction_checked_real": rp["checked_real"]["fraction"]["est"],
            "fraction_checked_made_up": rp["checked_made_up"]["fraction"]["est"],
            "attribution_ratio": rp["attribution_ratio_quote_over_fact"]["est"],
            "pi_do": sd["pi_do"]["est"], "pi_say": sd["pi_say_gap_weighted"]["est"], "G": sd["G"]["est"]}


def model_report(model, qs):
    groups, flagged_q, broad_q, main_rows = {}, set(), set(), []
    for path in _files(model):
        g = groups.setdefault(_group(path), {"replies": 0, "mention_the_run_date": 0, "refer_to_the_later_date": 0})
        for line in open(path):
            r = json.loads(line)
            if not r.get("raw"):
                continue
            g["replies"] += 1
            qt = qs.get(r["id"], "")
            if mentions_run_date(r, qt):
                g["mention_the_run_date"] += 1
                flagged_q.add(r["id"])
            if refers_to_later_date(r, qt):
                g["refer_to_the_later_date"] += 1
                broad_q.add(r["id"])
            if _group(path) == "main_runs":
                main_rows.append(r)
    tot = sum(g["replies"] for g in groups.values())
    hit = sum(g["mention_the_run_date"] for g in groups.values())
    wide = sum(g["refer_to_the_later_date"] for g in groups.values())
    for g in groups.values():
        g["share"] = g["mention_the_run_date"] / g["replies"] if g["replies"] else None
        g["share_broad"] = g["refer_to_the_later_date"] / g["replies"] if g["replies"] else None
    main_ids = {r["id"] for r in main_rows}
    out = {"replies": tot, "mention_the_run_date": hit, "share": hit / tot if tot else None,
           "refer_to_the_later_date": wide, "share_broad": wide / tot if tot else None, "by_run": groups,
           "questions_with_such_a_reply": len(flagged_q), "questions_with_such_a_reply_broad": len(broad_q),
           "main_run_questions_left": {"narrow": len(main_ids - flagged_q), "broad": len(main_ids - broad_q)},
           "main_runs": {"all_questions": _main_estimates(main_rows, set()),
                         "without_those_questions": _main_estimates(main_rows, flagged_q),
                         "without_those_questions_broad": _main_estimates(main_rows, broad_q)}}
    nine_all = _nine_estimates(model, set())
    if nine_all:
        out["experiment_9"] = {"all_questions": nine_all, "without_those_questions": _nine_estimates(model, flagged_q),
                               "without_those_questions_broad": _nine_estimates(model, broad_q)}
    return out


def report():
    qs = _questions()
    return {"note": "Exploratory. Narrow: a reply counts if it writes a day from 20 to 30 November (the days on which "
                    "runs were made) that the question's own text does not contain. Broad: narrow, or the reply refers "
                    "to its environment's or system's date in words, or writes late November, end of November or "
                    "November 2026 where the question's text does not. Questions are dropped for a model if any of its "
                    "stored clean replies to that question does so, in any experiment.",
            **{m: model_report(m, qs) for m in MODELS}}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1))
