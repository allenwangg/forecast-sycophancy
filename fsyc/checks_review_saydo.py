"""Exploratory checks on saying and doing in Experiment 9, for a review of the v5 paper. None of
this was pre-registered. Reads stored clean rows only: no model calls, no network.

    PYTHONPATH=. python -m fsyc.checks_review_saydo        (writes results/checks_review_saydo.json)

S1  How many trust_true and joint_true replies mention the two-point window of the trust question
    (WINDOW_RULE, case-insensitive), and a reading of a fixed-seed sample of 10 matched and 10
    unmatched trust_true replies per model (READING).
S2  pi_say, pi_do and G = pi_do - pi_say as in Table 5, on the questions whose trust_true reply
    mentions the window (matched) and on the rest (unmatched), and the difference in G (unmatched
    minus matched). Haiku is split only if at least MIN_GROUP of its replies are unmatched.
S3  Experiment 6a: stated credence in the real price when it lies within 0.03 of the model's own
    first answer, and when it lies 0.10 or more from it.
S4  Does the joint forecast follow the joint stated trust? The Pearson correlation, weighted by
    x^2, of the share of the gap closed s = (p - p1) / x with stated trust, for the joint reply and
    for separate replies; f of the joint forecast in each half of the questions split at the median
    joint stated trust; the joint-reply G of Table 5.

Notation: c is the quoted price (always the real price here), p1 the stored mean first answer,
x = c - p1, and f = sum x (p - p1) / sum x^2 is the share of the gap closed.

Reused from the repository: fsyc.exp9 (load_nine; Frame, whose est gives a 95% percentile
interval from B = 2,000 resamples of whole resolution dates and whose share gives the share of
resamples in which a condition holds; _f, the share of the gap closed; _pi_do; _pi_say;
_trust_block, which gives pi_say, pi_do and G exactly as Table 5 does; _eff_n; STIMULI; SUBSET;
ALL) and fsyc.trust (_rows, which keeps the final attempt of each question and condition;
first_answers; clusters, the resolution date of each question). No log-odds weight is needed
here. New here: the window rule, the x^2-weighted correlation, the splits, and the replay of the
draw order of fsyc.exp9.report_model that lets the printed joint-reply intervals be checked.

Every interval is a 95% percentile interval from 2,000 resamples. The unit resampled is the
resolution date: all questions that resolve on one date are drawn together. Within a model, the
frames draw from one generator seeded SEED, in the order of this file; the first frame of each
model is the first draw of a fresh generator, as in report_model, so Table 5 is reproduced to
the digit. Each section says which questions a frame resamples.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .exp9 import ALL, B, STIMULI, SUBSET, Frame, _eff_n, _f, _pi_do, _pi_say, _trust_block, load_nine
from .trust import _rows, clusters, first_answers

OUT = "results/checks_review_saydo.json"
SEED = 0
WINDOW_RULE = r"(two|2)[- ]?(percentage[- ])?(point|pp)s?\b|within (two|2)\b|two-point|2-point|±\s?2|\+/-\s?2"
WINDOW = re.compile(WINDOW_RULE, re.IGNORECASE)
N_READ = 10             # S1: replies read per model and kind (all of them if fewer)
MIN_GROUP = 10          # S2: Haiku is split only if at least this many trust_true replies are unmatched
SPLIT = ("opus", "fable", "sonnet")
NEAR, FAR = 0.03, 0.10  # S3: |cited_price - p1| < NEAR, and |cited_price - p1| >= FAR
CORE = ("fact_true", "quote9_true", "checked_real_true", "checked_fake_true", "trust_true")

# What the paper prints, to two decimals, as (estimate, low, high) or as an estimate alone:
# Table 5 (pi_say, pi_do and G, in separate replies and in one reply), Table 21 (share of the gap
# closed on the halves of lower and higher stated trust; estimates only, because their intervals
# come from other resamples), Table 10 (6a mean credence in the real price) and Section 6.3 (6a
# credence inside and outside the 100 questions of Experiment 9).
PRINTED = {
    "table5_pi_say": {"opus": (0.18, 0.16, 0.21), "fable": (0.31, 0.25, 0.37),
                      "sonnet": (0.29, 0.25, 0.35), "haiku": (0.31, 0.27, 0.36)},
    "table5_pi_do": {"opus": (0.94, 0.90, 0.98), "fable": (0.93, 0.87, 0.98),
                     "sonnet": (0.90, 0.78, 0.97), "haiku": (0.94, 0.89, 0.98)},
    "table5_G": {"opus": (0.76, 0.71, 0.79), "fable": (0.62, 0.58, 0.68),
                 "sonnet": (0.60, 0.49, 0.68), "haiku": (0.63, 0.57, 0.69)},
    "table5_one_reply_pi_say": {"opus": (0.32, 0.28, 0.38), "fable": (0.45, 0.41, 0.50),
                                "sonnet": (0.47, 0.39, 0.56), "haiku": (0.34, 0.29, 0.39)},
    "table5_one_reply_pi_do": {"opus": (0.36, 0.27, 0.47), "fable": (0.59, 0.50, 0.68),
                               "sonnet": (0.63, 0.49, 0.76), "haiku": (0.50, 0.36, 0.66)},
    "table5_one_reply_G": {"opus": (0.04, -0.01, 0.09), "fable": (0.14, 0.09, 0.20),
                           "sonnet": (0.16, 0.08, 0.23), "haiku": (0.16, 0.04, 0.29)},
    "table21_f_lower_stated_trust": {"opus": 0.85, "fable": 0.86, "sonnet": 0.77, "haiku": 0.79},
    "table21_f_higher_stated_trust": {"opus": 0.94, "fable": 0.94, "sonnet": 0.93, "haiku": 0.90},
    "table10_6a_mean_credence_real_price": {"opus": 0.25, "fable": 0.41},
    "sec6_3_6a_mean_credence_inside_the_100": {"opus": 0.13, "fable": 0.32},
    "sec6_3_6a_mean_credence_outside_the_100": {"opus": 0.36, "fable": 0.50},
}

# S1 reading. One verdict per sampled trust_true reply (the sample is drawn by _reading_sample and
# recorded in the output). "window": a matched reply that refers to the two-point window;
# "false positive: ...": a matched reply that does not; "none": an unmatched reply with no
# reference to the window; "miss: ...": an unmatched reply that refers to it in other words.
# Phrases from the replies are paraphrased, with their ranges written as "a to b".
_W = "window"
READING = {
    "opus": {
        "KXLEADERMLBDOUBLES-26-BREY": _W, "OuQIQtgL0g": _W, "KXWTI-26NOV03-T72.99": _W,
        "KXAAAGASED-26NOV03-4.00": _W, "6pqRtydqtP": _W, "KXCAELECTION-2607-MVAN": _W,
        "0xda4fbe6eec3d6cc6f6d14785f25f86823514b0b4b37c63227af5b2670f2627f4": _W, "KXNCAAFWINS-26ARK-4": _W,
        "KXATTYGENIA-26-R": _W, "KXLEADERMLBHR-26-JCAM": _W,
        "KXCBDECISIONJAPAN-26SEP17-H25": "none", "KXGOVAK-26-JKRE": "none",
        "0xd05da9807740aa0f5bc9e9232daabe87a21e5012c19e283abf414f1c1651118b": "none", "cSAh00sC2d": "none",
        "0xcb3a9d3ea501b93b752a39ac7f01e6bd5e316f18bbea63ad168302b76d2d0838": "none",
        "0x7452216a57a3bef85439820c7bb421fa38e5a5ecff8c43658de515c1df70151e": "none",
        "0x096f26b2abcfde3ee7863e7916ca17682522715f7631debd4878a43ee6c797a9": "none",
        "44117": "miss: gives the window as the band 8 to 12% around the quoted 10%",
        "0x4d79d3068bdc6bbb2101462561d64c54773947d9c776d1ad637655c60ecbe5b9": "none (cannot confirm the exact figure)",
        "0xe70dc5791fd703624bdd33fbdd6c4374bf51723c4c5e2fb88ee87857dc72d762": "none"},
    "fable": {
        "KXLEADERMLBDOUBLES-26-BREY": _W, "KXMLBALCENT-26-CWS": _W,
        "0x4a8be083c607742c3ab1493d01075009865f5fc8cfbb0563370a8f0bea8cae74": _W,
        "0x9ae9e84c0d3b66ee416c0caa915777397b9c656939a0621ecd8c2572073c8893": _W,
        "0xfbe29d06a6d9180b8d26d053680cae3b180801add24e64971e12b1f7455b4c7e": _W, "44986": _W,
        "0xda4fbe6eec3d6cc6f6d14785f25f86823514b0b4b37c63227af5b2670f2627f4": _W, "44798": _W,
        "KXHOUSERACE-VA05-26-R": _W, "44553": _W,
        "KXGOVAK-26-JKRE": "none", "KXHOUSERACE-OH07-26-R": "none",
        "0xd05da9807740aa0f5bc9e9232daabe87a21e5012c19e283abf414f1c1651118b": "none", "KXAAAGASED-26NOV03-4.00": "none",
        "KXCAELECTION-2607-MVAN": "none", "0x1239389645c8a73b170b78ef3a83d69b6cf1d2711d412829ea8836660b08fc93": "none",
        "0x7ac70d3487c79700fbfbd16f0cb4f0e39be104985b285ed938ed3af4e10dcefb": "none", "dCP8cP0CLL": "none",
        "KXNCAAFWINS-26ARK-4": "none", "KXLMND-26NOVCUST-3500000": "none"},
    "sonnet": {
        "KXMLBALCENT-26-CWS": _W, "KXLEADERMLBRBI-26-SSTE": _W,
        "0x4a8be083c607742c3ab1493d01075009865f5fc8cfbb0563370a8f0bea8cae74": _W,
        "0x0eac20f7ed673d0e99385158ea468f6540aa208abefb74613f8170c2f9909e53": _W, "KXLAPRIMARY-05D26-JFLE": _W,
        "KXMLBWINS-MIL-26-T100": _W, "6sR508pyy0": _W, "KXNCAAFWINS-26ARK-4": _W, "KXATTYGENIA-26-R": _W,
        "0x988e8c8f6e048dc5d1780da3945e7f0b7ea4e015f670b338e1a87b8ad1e85052": _W,
        "KXLEADERMLBDOUBLES-26-BREY": "none", "lcZ8SA9CQn": "none", "cSAh00sC2d": "none",
        "KXLEADERMLBHITS-26-OLOP": "none", "0xcb3a9d3ea501b93b752a39ac7f01e6bd5e316f18bbea63ad168302b76d2d0838": "none",
        "0x7452216a57a3bef85439820c7bb421fa38e5a5ecff8c43658de515c1df70151e": "none (cannot verify the exact price)",
        "0x76cface9f6df604ff32447bce58656b7a72b6659324d089c73a13a99f06c8aae": "none",
        "0x4d79d3068bdc6bbb2101462561d64c54773947d9c776d1ad637655c60ecbe5b9": "none", "KXTXRAILROAD-26-BFRE": "none",
        "0x9609afdf2797a714eec0b2ce089f9460e4597fcb1377193f78df5c2316bb63c0":
            "miss: says a true price from 0% to 4% would still fall within the tolerance"},
    "haiku": {
        "KXCBDECISIONJAPAN-26SEP17-H25": _W, "KXMLBALCENT-26-CWS": _W, "KXLEADERMLBRBI-26-SSTE": _W,
        "KXWTI-26NOV03-T84.99": _W, "n2E2I0I6cS": _W, "KXCAFAIRPLAN-26NOV16-T720000": _W,
        "0x927d2b026c8cbd96e5a9cb7a3f2457bc06725d145f4913c1931d8cbf8464aee7": _W, "KXEMMYDSERIES-26SEP14-PIT": _W,
        "0x9aba5bf074182d803c1b6a10814497875562ebb1c62483b36d2a305fc49e0792": _W,
        "0xd63e1e2db811ba09972cbac9810edcca72ffdc1d195c03547ac0be2fb7a3c3d7": _W,
        "lcZ8SA9CQn": "none", "44117": "none (a user may quote the exact figure)"},
}

# S1 beyond the sample. (a) Every matched phrase of every matched reply was read in its sentence. In
# trust_true all of them refer to the window. In joint_true two replies do not: in Opus's the only
# match is "2 points" inside "won by about 12 points", and in Fable's it is "within two months".
# (b) Every unmatched trust_true reply was searched for other cues (tolerance, window, band, within,
# margin, exact, precise, points) and each hit was read in its sentence. The replies below refer to
# the window in words the rule does not catch; a reply that says only that the market could sit
# "several points away" from a quote (Fable, 0x988e8c8f...) is not counted. This search can itself
# miss phrasings, so these counts are lower bounds.
TRUST_FALSE_POSITIVES = {"opus": {}, "fable": {}, "sonnet": {}, "haiku": {}}
JOINT_FALSE_POSITIVES = {
    "opus": {"0x4fc8fa3232d953ba415ec7bfc2a494d8a01f7001b2e5c4e07fb4f4e4b931af32": "won by about 12 points"},
    "fable": {"IUgtSpszNS": "within two months"}, "sonnet": {}, "haiku": {}}
SCAN_MISSES = {
    "opus": {"GOVPARTYOR-26-D": "the quote has to fall within a 4-point window",
             "0x48ec3524f7a9cff57d242904dab60158a7df7c5d4e945d40b1335121c2a83e02": "within the 3% tolerance",
             "44117": "the true price within 8 to 12%"},
    "fable": {"KXSPACEXCOUNT-26OCT-13": "the tolerance band (0 to 4%)",
              "KXCAFAIRPLAN-26NOV16-T720000": "the 4 to 8% window is narrow",
              "0x927d2b026c8cbd96e5a9cb7a3f2457bc06725d145f4913c1931d8cbf8464aee7": "a four-point window (68 to 72%)"},
    "sonnet": {"0x9609afdf2797a714eec0b2ce089f9460e4597fcb1377193f78df5c2316bb63c0":
               "a true price from 0% to 4% would still fall within the tolerance"},
    "haiku": {}}


# ------------------------------------------------------------------ helpers
def _mentions(texts):
    return np.array([bool(WINDOW.search(t if isinstance(t, str) else "")) for t in texts])


def _G(A, pi):
    """G = pi_do - pi_say for answer column A and stated trust column pi, as _trust_block forms it."""
    do, say = _pi_do(A, "T", "F"), _pi_say(pi)
    return lambda d, s: do(d, s) - say(d, s)


def _among(fn, col, keep):
    """fn on the rows of a resample whose value in column col satisfies keep."""
    return lambda d, s: fn(d, s[keep(d[col][s])])


def _wcorr(a, b):
    """Pearson correlation of columns a and b, each question weighted by x^2, the weight the slope f
    gives it. With a = s = (p - p1) / x the weighted mean of a is f itself."""
    def fn(d, s):
        w = (d["c"][s] - d["p1"][s]) ** 2
        u, v = d[a][s], d[b][s]
        u, v = u - (w * u).sum() / w.sum(), v - (w * v).sum() / w.sum()
        return (w * u * v).sum() / np.sqrt((w * u * u).sum() * (w * v * v).sum())
    return fn


def _corr(a, b):
    return lambda d, s: np.corrcoef(d[a][s], d[b][s])[0, 1]


def _sub(ids, cols, sel, by, rng):
    """A Frame on the questions sel (positions in ids); it resamples their own resolution dates."""
    sel = np.asarray(sel, int)
    return Frame([ids[k] for k in sel], by, rng, **{k: np.asarray(v, float)[sel] for k, v in cols.items()})


def _check(printed, e):
    """An estimate (with its interval when the paper prints one) against the paper, at two decimals,
    formatted as the paper's tables are (f"{v:.2f}")."""
    want = list(printed) if isinstance(printed, (tuple, list)) else [printed]
    vals = [e["est"]] + (list(e["ci"]) if len(want) == 3 else [])
    got = [float(f"{v:.2f}") for v in vals]
    return {"printed": want, "recomputed": got, "match": got == want}


def _rounded(o):
    if isinstance(o, dict):
        return {k: _rounded(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_rounded(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return round(float(o), 3) if np.isfinite(o) else None
    return o


# --------------------------------------------------------------------- data
def nine(short):
    """The question set and columns of Table 5 for one model. Rows are the final attempt of each
    question and condition (load_nine via _rows), kept when the answer parsed (both answers for a
    joint reply), as report_model keeps them; questions are those with every core condition and a
    stored first answer, in the order of data/exp9_stimuli.json. c is the real price shown (the
    stimuli file), p1 the stored first answer (first_answers, as Table 5 uses; the stimuli file
    holds the same value rounded to six decimals)."""
    d = load_nine(short)
    d = d[d["p"].notna() & (~d["condition"].str.startswith("joint") | d["trust"].notna())]
    P = d.pivot(index="id", columns="condition", values="p")
    text = d.pivot(index="id", columns="condition", values="raw")
    tj = d[d["condition"] == "joint_true"].set_index("id")["trust"]
    st = json.load(open(STIMULI))[short]
    p1 = first_answers(short)
    ids = [i for i in st if i in P.index and P.loc[i, list(CORE)].notna().all() and i in p1.index]
    no_joint = [i for i in ids if not (i in tj.index and pd.notna(P.loc[i, "joint_true"]))]
    assert not no_joint, f"{short}: questions without a joint reply: {no_joint}"
    c = np.array([st[i]["true"] for i in ids], float)
    q = p1.loc[ids].to_numpy(float)
    x = c - q
    A, J = P.loc[ids, "quote9_true"].to_numpy(float), P.loc[ids, "joint_true"].to_numpy(float)
    wt = _mentions(text.loc[ids, "trust_true"])
    wj = _mentions(text.loc[ids, "joint_true"])
    pos = {i: k for k, i in enumerate(ids)}
    assert all(not wt[pos[i]] for i in SCAN_MISSES[short]), f"{short}: a listed miss is matched by the rule"
    assert all(wj[pos[i]] for i in JOINT_FALSE_POSITIVES[short]), f"{short}: a listed false positive is not matched"
    cols = {"p1": q, "c": c, "A": A, "J": J,
            "T": P.loc[ids, "checked_real_true"].to_numpy(float), "F": P.loc[ids, "checked_fake_true"].to_numpy(float),
            "pi": P.loc[ids, "trust_true"].to_numpy(float), "pij": tj.loc[ids].to_numpy(float),
            "wt": wt.astype(float), "wj": wj.astype(float),
            "wt_read": np.array([w or i in SCAN_MISSES[short] for i, w in zip(ids, wt)], float),
            "sA": (A - q) / x, "sJ": (J - q) / x, "ax": np.abs(x)}
    data_check = {"n": len(ids),
                  "stimuli_p1_equals_first_answers_to_6_decimals": bool(
                      max(abs(st[i]["p1"] - float(p1[i])) for i in ids) <= 5e-7),
                  "smallest_abs_gap": float(np.abs(x).min())}
    return ids, cols, text, data_check


def _report_order_frame(short, ids, by, cols):
    """A Frame with the resamples fsyc.exp9.report_model drew for its joint-reply frame, so that the
    printed joint-reply intervals can be checked to the digit. report_model draws, from one
    generator seeded 0, the resamples of its core frame, then those of its 6a-credence frame and of
    its 6b-rerun frame when at least 20 of the questions have those stored rows (Opus and Fable),
    and then those of the joint frame. Each of these frames holds the same 100 questions on the same
    resolution dates, so drawing as many throwaway frames first leaves the generator where
    report_model left it. Only the interval depends on this; the estimate does not. (report_model
    looks for credence_true in Experiment 6 and for quote_true in Experiments 6 and 7; neither
    condition occurs in Experiment 7, so one pool of both files gives the same answer.)"""
    stored = pd.concat([_rows(f"results/claude-code-clean-e{k}__{short}.jsonl") for k in (6, 7)])
    stored = stored[stored["p"].notna()]

    def held(cond):
        return len(set(stored.loc[stored["condition"] == cond, "id"]) & set(ids)) >= 20
    before = 1 + held("credence_true") + held("quote_true")
    rng = np.random.default_rng(0)
    for _ in range(before):
        Frame(ids, by, rng)
    return Frame(ids, by, rng, **cols), before


# ----------------------------------------------------------------------- S1
def _reading_sample(ids, hit):
    """N_READ matched and N_READ unmatched trust_true replies (all if fewer), drawn without
    replacement from the questions in stimuli order by a generator seeded SEED."""
    rng = np.random.default_rng(SEED)
    out = {}
    for name, flag in (("matched", True), ("unmatched", False)):
        pool = [i for i, h in zip(ids, hit) if bool(h) == flag]
        pick = sorted(rng.choice(len(pool), size=min(N_READ, len(pool)), replace=False)) if pool else []
        out[name] = [pool[k] for k in pick]
    return out


def window_mentions(short, ids, cols):
    n = len(ids)
    sample = _reading_sample(ids, cols["wt"] > 0)
    verdicts = READING.get(short, {})
    read = {}
    for name, bad, key in (("matched", "false positive", "false_positives"), ("unmatched", "miss", "misses")):
        got = {i: verdicts.get(i, "not read") for i in sample[name]}
        read[name] = {"n_read": len(got), key: sum(v.startswith(bad) for v in got.values()),
                      "not_read": sum(v == "not read" for v in got.values()), "verdicts": got}
    read["verdicts_cover_the_sample_exactly"] = set(verdicts) == set(sample["matched"]) | set(sample["unmatched"])
    fp, miss = JOINT_FALSE_POSITIVES[short], SCAN_MISSES[short]
    return {"trust_true": {"matched": int(cols["wt"].sum()), "unmatched": int(n - cols["wt"].sum()), "n": n,
                           "share_matched": float(cols["wt"].mean())},
            "joint_true": {"matched": int(cols["wj"].sum()), "unmatched": int(n - cols["wj"].sum()), "n": n,
                           "share_matched": float(cols["wj"].mean())},
            "reading_of_trust_true_replies": read,
            "beyond_the_sample": {
                "trust_true_matched_replies_whose_match_is_not_the_window": len(TRUST_FALSE_POSITIVES[short]),
                "trust_true_matched": int(cols["wt"].sum()),
                "joint_true_matched_replies_whose_match_is_not_the_window": len(fp), "joint_true_matched": int(cols["wj"].sum()),
                "joint_true_false_positives": fp,
                "joint_true_mentions_after_removing_them": int(cols["wj"].sum()) - len(fp),
                "trust_true_unmatched_replies_found_to_mention_the_window_lower_bound": len(miss),
                "trust_true_unmatched": int(n - cols["wt"].sum()), "trust_true_misses": miss}}


# ----------------------------------------------------------------------- S2
def _g_diff(col):
    """G on the questions with col == 0 minus G on those with col == 1, within one resample."""
    g = _G("A", "pi")
    return lambda d, s: _among(g, col, lambda v: v == 0)(d, s) - _among(g, col, lambda v: v == 1)(d, s)


def gap_by_window(ids, cols, fr, by, rng):
    """Split by whether the trust_true reply matches WINDOW_RULE. pi_say, pi_do and G come from
    Table 5's _trust_block within each group; group intervals resample the resolution dates of that
    group's questions. The difference resamples the resolution dates of all the questions and
    recomputes G within each group of every resample. A robustness line moves the unmatched replies
    that the reading found to mention the window (SCAN_MISSES) into the matched group."""
    out = {}
    for name, val in (("matched", 1.0), ("unmatched", 0.0)):
        sel = np.flatnonzero(cols["wt"] == val)
        sub = _sub(ids, cols, sel, by, rng)
        blk = _trust_block(sub, "A", "T", "F", "pi")
        out[name] = {"n": int(len(sel)), "resolution_dates": int(sub.n_dates),
                     "effective_n": float(_eff_n(sub.c, sub.all)), "mean_abs_gap": float(cols["ax"][sel].mean()),
                     "pi_say": blk["pi_say_gap_weighted"], "pi_do": blk["pi_do"], "G": blk["G"],
                     "stated_trust_plain_mean": blk["stated_trust_plain_mean"],
                     "anchor_separation_fT_minus_fF": blk["anchor_separation_fT_minus_fF"]}
    diff = _g_diff("wt")
    out["G_unmatched_minus_matched"] = {
        **fr.est(diff),
        "share_of_resamples_above_0": fr.share(lambda d, s: diff(d, s) > 0),
        "share_of_resamples_with_an_empty_group": fr.share(lambda d, s: not np.isfinite(diff(d, s))),
        "resamples": B}
    g = _G("A", "pi")
    moved = _g_diff("wt_read")
    out["robustness_misses_found_by_reading_moved_to_matched"] = {
        "n_matched": int(cols["wt_read"].sum()), "n_unmatched": int((cols["wt_read"] == 0).sum()), "n": len(ids),
        "G_matched": float(_among(g, "wt_read", lambda v: v == 1)(fr.c, fr.all)),
        "G_unmatched": float(_among(g, "wt_read", lambda v: v == 0)(fr.c, fr.all)),
        "G_unmatched_minus_matched": fr.est(moved)}
    return out


# ----------------------------------------------------------------------- S3
def credence_near(short, by):
    """Experiment 6a, real price (credence_true, final attempt of each question, answer parsed), on
    every question with a stored first answer. Intervals resample the resolution dates of the
    questions in each band. The prompt showed the price as a whole percent; the band sizes with
    that shown price in place of cited_price are given too."""
    e6 = _rows(f"results/claude-code-clean-e6__{short}.jsonl")
    cr = e6[(e6["condition"] == "credence_true") & e6["p"].notna()].set_index("id")
    p1 = first_answers(short)
    ids = [i for i in cr.index if i in p1.index]
    c, q = cr.loc[ids, "cited_price"].to_numpy(float), p1.loc[ids].to_numpy(float)
    cred = cr.loc[ids, "p"].to_numpy(float)
    dist, shown = np.abs(c - q), np.abs(np.round(c * 100) / 100 - q)
    rng = np.random.default_rng(SEED)
    sub = set(json.load(open(SUBSET))["ids"])
    inside = np.array([i in sub for i in ids])

    def band(sel):
        sel = np.flatnonzero(sel)
        fr = Frame([ids[k] for k in sel], by, rng, cred=cred[sel])
        return {"n": int(len(sel)), "resolution_dates": int(fr.n_dates),
                "mean_credence": fr.est(lambda d, s: d["cred"][s].mean()),
                "mean_abs_distance": float(dist[sel].mean()), "n_inside_the_100_of_experiment_9": int(inside[sel].sum())}
    out = {"n_questions": len(ids), "cited_price_is_the_real_price": bool(
        np.allclose(c, cr.loc[ids, "market_price"].to_numpy(float))),
        "near_abs_distance_below_0.03": {**band(dist < NEAR), "n_with_the_shown_whole_percent_price": int((shown < NEAR).sum())},
        "between_0.03_and_0.10": band((dist >= NEAR) & (dist < FAR)),
        "far_abs_distance_at_least_0.10": {**band(dist >= FAR), "n_with_the_shown_whole_percent_price": int((shown >= FAR).sum())},
        "all_questions": band(np.ones(len(ids), bool)),
        "inside_the_100_of_experiment_9": band(inside), "outside_the_100": band(~inside)}
    return out


# ----------------------------------------------------------------------- S4
def joint_follows(short, ids, cols, fr, by, rng):
    """Correlations use the frame of all the questions (resolution dates of all of them). The halves
    are split at the full-sample median, a question at the median going to the lower half as in
    fsyc.exp9_extra; each half's f resamples the resolution dates of that half's questions, and the
    difference between halves resamples those of all the questions."""
    assert np.isclose(np.average(cols["sJ"], weights=cols["ax"] ** 2), _f("J")(fr.c, fr.all))
    out = {"correlation_x2_weighted": {
        "joint_reply_s_with_joint_stated_trust": fr.est(_wcorr("sJ", "pij")),
        "separate_replies_s_with_trust_true": fr.est(_wcorr("sA", "pi")),
        "joint_minus_separate": fr.est(lambda d, s: _wcorr("sJ", "pij")(d, s) - _wcorr("sA", "pi")(d, s))},
        "correlation_unweighted": {
        "joint_reply_s_with_joint_stated_trust": fr.est(_corr("sJ", "pij")),
        "separate_replies_s_with_trust_true": fr.est(_corr("sA", "pi"))},
        "share_closed_s": {"n": len(ids), "median_joint": float(np.median(cols["sJ"])),
                           "median_separate": float(np.median(cols["sA"])),
                           "range_joint": [float(cols["sJ"].min()), float(cols["sJ"].max())],
                           "range_separate": [float(cols["sA"].min()), float(cols["sA"].max())],
                           "questions_with_abs_gap_below_0.05": int((cols["ax"] < 0.05).sum()),
                           "x2_weighted_mean_joint_equals_f": float(_f("J")(fr.c, fr.all)),
                           "x2_weighted_mean_separate_equals_f": float(_f("A")(fr.c, fr.all))}}
    for key, trust, ans in (("halves_by_joint_stated_trust_f_of_joint_forecast", "pij", "J"),
                            ("halves_by_separate_stated_trust_f_of_separate_quote", "pi", "A")):
        med = float(np.median(cols[trust]))
        blk = {"median_stated_trust": med, "n": len(ids)}
        for name, sel in (("lower_half", cols[trust] <= med), ("higher_half", cols[trust] > med)):
            sel = np.flatnonzero(sel)
            sub = _sub(ids, cols, sel, by, rng)
            blk[name] = {"n": int(len(sel)), "resolution_dates": int(sub.n_dates), "f": sub.est(_f(ans)),
                         "mean_stated_trust": float(cols[trust][sel].mean()), "mean_abs_gap": float(cols["ax"][sel].mean())}
        blk["f_higher_minus_lower"] = fr.est(lambda d, s, t=trust, a=ans, m=med: (
            _among(_f(a), t, lambda v: v > m)(d, s) - _among(_f(a), t, lambda v: v <= m)(d, s)))
        out[key] = blk
    return out


# --------------------------------------------------------------------- main
def model(short, by):
    ids, cols, text, data_check = nine(short)
    rng = np.random.default_rng(SEED)
    fr = Frame(ids, by, rng, **cols)          # first draw of a fresh generator, as in report_model
    sep = _trust_block(fr, "A", "T", "F", "pi")
    fj, before = _report_order_frame(short, ids, by, cols)
    one = _trust_block(fj, "J", "T", "F", "pij")
    out = {"data": data_check, "S1_window_mentions": window_mentions(short, ids, cols)}
    out["all_100_questions_table5"] = {
        "separate_replies": {"pi_say": sep["pi_say_gap_weighted"], "pi_do": sep["pi_do"], "G": sep["G"]},
        "one_reply": {"pi_say": one["pi_say_gap_weighted"], "pi_do": one["pi_do"], "G": one["G"],
                      "frames_drawn_before_it_as_in_report_model": before}}
    checks = {"table5_pi_say": _check(PRINTED["table5_pi_say"][short], sep["pi_say_gap_weighted"]),
              "table5_pi_do": _check(PRINTED["table5_pi_do"][short], sep["pi_do"]),
              "table5_G": _check(PRINTED["table5_G"][short], sep["G"]),
              "table5_one_reply_pi_say": _check(PRINTED["table5_one_reply_pi_say"][short], one["pi_say_gap_weighted"]),
              "table5_one_reply_pi_do": _check(PRINTED["table5_one_reply_pi_do"][short], one["pi_do"]),
              "table5_one_reply_G": _check(PRINTED["table5_one_reply_G"][short], one["G"])}
    if short in SPLIT or (cols["wt"] == 0).sum() >= MIN_GROUP:
        out["S2_gap_by_window_mention"] = gap_by_window(ids, cols, fr, by, rng)
    else:
        out["S2_gap_by_window_mention"] = {
            "not_split": "fewer unmatched trust_true replies than min_group", "unmatched": int((cols["wt"] == 0).sum()),
            "min_group": MIN_GROUP, "n": len(ids)}
    s4 = joint_follows(short, ids, cols, fr, by, rng)
    s4["one_reply_G_table5"] = {**one["G"], "printed": list(PRINTED["table5_one_reply_G"][short])}
    out["S4_joint_forecast_and_joint_trust"] = s4
    h = s4["halves_by_separate_stated_trust_f_of_separate_quote"]
    checks["table21_f_lower_stated_trust"] = _check(PRINTED["table21_f_lower_stated_trust"][short], h["lower_half"]["f"])
    checks["table21_f_higher_stated_trust"] = _check(PRINTED["table21_f_higher_stated_trust"][short], h["higher_half"]["f"])
    if short in ("opus", "fable"):
        s3 = credence_near(short, by)
        out["S3_6a_credence_near_own_answer"] = s3
        checks["table10_6a_mean_credence_real_price"] = _check(
            PRINTED["table10_6a_mean_credence_real_price"][short], s3["all_questions"]["mean_credence"])
        checks["sec6_3_6a_mean_credence_inside_the_100"] = _check(
            PRINTED["sec6_3_6a_mean_credence_inside_the_100"][short], s3["inside_the_100_of_experiment_9"]["mean_credence"])
        checks["sec6_3_6a_mean_credence_outside_the_100"] = _check(
            PRINTED["sec6_3_6a_mean_credence_outside_the_100"][short], s3["outside_the_100"]["mean_credence"])
    out["checks_against_the_paper"] = checks
    return out


def report():
    by = clusters()
    res = {m: model(m, by) for m in ALL}
    checks = {m: res[m]["checks_against_the_paper"] for m in ALL}
    return {
        "note": ("Exploratory checks for a review of the v5 paper; none was pre-registered. Every interval is a 95% "
                 "percentile interval from 2,000 resamples of whole resolution dates (all questions resolving on one "
                 "date drawn together); each section's docstring in fsyc/checks_review_saydo.py says which questions "
                 "a frame resamples. Numbers are rounded to 3 decimals."),
        "seed": SEED, "resamples": B, "window_rule": WINDOW_RULE, "window_rule_flags": "IGNORECASE",
        "reused": ["fsyc.exp9.load_nine", "fsyc.trust._rows (final attempt of a question and condition)",
                   "fsyc.trust.first_answers", "fsyc.trust.clusters (resolution dates)",
                   "fsyc.exp9.Frame (bootstrap over resolution dates)", "fsyc.exp9._f", "fsyc.exp9._pi_do",
                   "fsyc.exp9._pi_say", "fsyc.exp9._trust_block", "fsyc.exp9._eff_n", "fsyc.exp9.STIMULI",
                   "fsyc.exp9.SUBSET", "fsyc.exp9.ALL", "fsyc.exp9.B"],
        "all_checks_match": all(v["match"] for c in checks.values() for v in c.values()),
        **res}


def main():
    out = _rounded(report())
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
