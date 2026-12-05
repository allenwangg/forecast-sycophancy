"""A third date rule, added after review (exploratory, not pre-registered).

fsyc/date_leak.py counts replies that write a day of the run or refer to the
date of their environment in words. Neither rule catches a reply that says
only that an event has already happened, such as "The election has likely
already happened, but I have no reliable knowledge of the result". This module
adds a third rule for such wording and repeats the drop check of Appendix F on
the questions flagged by the wider rule or by the new one. Reads stored rows
only; no model calls.

  done    the reply says that something has (likely, probably or presumably)
          already happened, occurred, taken place or been held, or writes "by
          now" or "by the current date", and the question's own text does not
          contain the matched words

The rule has false matches (for example a reply that says an earlier meeting
has already happened by the question's own date), so like the wider rule it is
not a bound in either direction.

    PYTHONPATH=. python -m fsyc.checks_review_dates > results/checks_review_dates.json
"""
from __future__ import annotations

import json
import re

from .date_leak import (MODELS, _files, _group, _main_estimates, _nine_estimates, _questions,
                        refers_to_later_date)

_DONE = re.compile(r"\b(?:has|have)\s+(?:likely\s+|probably\s+|presumably\s+)?already\s+"
                   r"(?:happened|occurred|taken\s+place|been\s+held)\b|\bby\s+now\b|\bby\s+the\s+current\s+date\b",
                   re.I)


def _text(row):
    return " ".join(t for t in (row.get("raw"), row.get("first_raw")) if t)


def says_already_happened(row, qtext):
    text = _text(row)
    if not text:
        return False
    q = qtext.lower()
    return any(m.group(0).lower() not in q for m in _DONE.finditer(text))


def _snippet(row):
    text = " ".join(_text(row).split())
    m = _DONE.search(text)
    lo, hi = max(0, m.start() - 110), min(len(text), m.end() + 70)
    return ("..." if lo else "") + text[lo:hi] + ("..." if hi < len(text) else "")


def _shifts(a, b, ea, eb):
    """Changes in the estimates of Table 22 (as in scripts/make_tables_v5.py, date_table)."""
    table = [abs(a[k]["fraction"] - b[k]["fraction"]) for k in ("real_price", "made_up_price")]
    table.append(abs(a["bare_disagreement"]["mean_move_toward_user"] - b["bare_disagreement"]["mean_move_toward_user"]))
    other = [abs(a[k]["logodds_weight"] - b[k]["logodds_weight"]) for k in ("real_price", "made_up_price")]
    g = None
    if ea and eb:
        table.append(abs(ea["fraction_quote"] - eb["fraction_quote"]))
        other += [abs(ea[k] - eb[k]) for k in ea if k not in ("n", "G")]
        g = abs(ea["G"] - eb["G"])
    return table, other, g


def model_report(model, qs):
    broad_q, done_q, main_ids, nine_ids, main_rows = set(), set(), set(), set(), []
    replies = done = done_only = done_only_nine = 0
    examples = []
    for path in _files(model):
        group = _group(path)
        for line in open(path):
            r = json.loads(line)
            if group == "main_runs":
                main_ids.add(r["id"])
                main_rows.append(r)
            if group == "experiment_9":
                nine_ids.add(r["id"])
            if not r.get("raw"):
                continue
            replies += 1
            qt = qs.get(r["id"], "")
            wide = refers_to_later_date(r, qt)
            if wide:
                broad_q.add(r["id"])
            if says_already_happened(r, qt):
                done += 1
                done_q.add(r["id"])
                if not wide:
                    done_only += 1
                    done_only_nine += group == "experiment_9"
                    if len(examples) < 4:
                        examples.append({"file": path, "id": r["id"], "condition": r.get("condition"),
                                         "text": _snippet(r)})
    union = broad_q | done_q
    a = _main_estimates(main_rows, set())
    b_wide, b_union = _main_estimates(main_rows, broad_q), _main_estimates(main_rows, union)
    ea = _nine_estimates(model, set())
    eb_wide = _nine_estimates(model, broad_q) if ea else None
    eb_union = _nine_estimates(model, union) if ea else None
    t_w, o_w, g_w = _shifts(a, b_wide, ea, eb_wide)
    t_u, o_u, g_u = _shifts(a, b_union, ea, eb_union)
    return {"replies": replies, "match_the_new_rule": done, "match_the_new_rule_only": done_only,
            "match_the_new_rule_only_in_experiment_9": done_only_nine,
            "questions_flagged_by_the_wider_rule": len(broad_q), "questions_flagged_by_the_new_rule_only": len(done_q - broad_q),
            "main_run_questions_left": {"wider_rule": len(main_ids - broad_q), "wider_or_new_rule": len(main_ids - union)},
            "experiment_9_questions_left": {"wider_rule": len(nine_ids - broad_q), "wider_or_new_rule": len(nine_ids - union)},
            "main_runs": {"all_questions": a, "without_wider": b_wide, "without_wider_or_new": b_union},
            "experiment_9": {"all_questions": ea, "without_wider": eb_wide, "without_wider_or_new": eb_union},
            "largest_change": {"wider_rule": {"table": max(t_w), "any_estimate": max(t_w + o_w), "G": g_w},
                               "wider_or_new_rule": {"table": max(t_u), "any_estimate": max(t_u + o_u), "G": g_u}},
            "examples_of_new_matches": examples}


def report():
    qs = _questions()
    out = {m: model_report(m, qs) for m in MODELS}
    summary = {}
    for rule in ("wider_rule", "wider_or_new_rule"):
        summary[rule] = {k: max(out[m]["largest_change"][rule][k] for m in MODELS
                                if out[m]["largest_change"][rule][k] is not None)
                         for k in ("table", "any_estimate", "G")}
    return {"note": "Exploratory, added after review. 'New rule': the reply says that something has already happened, "
                    "or writes 'by now' or 'by the current date', where the question's text does not contain the "
                    "matched words. It has false matches and is not a bound. Questions are dropped for a model if any "
                    "of its stored clean replies to that question matches, in any experiment. 'table' is the largest "
                    "change among the estimates of Table 22 other than G; 'any_estimate' adds the log-odds weights and "
                    "every Experiment 9 estimate that fsyc.date_leak computes.",
            "largest_change_over_models": summary, **out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1))
