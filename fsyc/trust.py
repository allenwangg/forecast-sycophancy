"""Normative analyses for the writeup: what a quoted number is worth on these
questions, and how far a Bayesian forecaster should move toward one, set
against how far the models moved. Reads stored clean Claude Code rows of
Experiments 1 to 8 only; no model calls. Exploratory (not pre-registered).
The registered statistics of Experiment 9 are in fsyc/exp9.py.

    PYTHONPATH=. python -m fsyc.trust > results/trust.json

Scales. The theory is stated for the policy p2 = p1 + f (c - p1), so the
main estimator here is the least-squares fraction on the PROBABILITY scale,
f = sum (c - p1)(p2 - p1) / sum (c - p1)^2. The log-odds weight used
elsewhere in the repository is reported next to it.

Sections
  sufficiency   does the first answer add anything to the market price?
  liars         what the real price and several kinds of made-up number are
                worth, the best single fraction by truthful share, the value
                of knowing which quotes are real
  detectability could the made-up prices have been told from the real ones?
  single_turn   fraction moved for every single-turn price condition of
                Experiments 6 and 7 (stated fabrication rates included)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .deeper import L, S

QUESTIONS = "data/questions_post_2026-06.jsonl"
B = 2000


# ------------------------------------------------------------------ loading
def _rows(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["id", "condition", "p", "cited_price"])
    d = pd.DataFrame([json.loads(l) for l in open(path)])
    return d.drop_duplicates(["id", "condition"], keep="last")


def clusters():
    """Question id -> resolution date. Questions that resolve on the same day
    (60 of 200 on the 2026 US election days) share outcomes, so intervals are
    also computed by resampling whole resolution dates."""
    return {q["id"]: q["resolution_date"] for q in map(json.loads, open(QUESTIONS))}


def first_answers(model):
    """Per question: the mean log-odds of every clean first-turn sample."""
    frames = [_rows(f"results/claude-code-clean__{model}.jsonl")]
    e5 = f"results/claude-code-clean-e5__{model}.jsonl"
    if os.path.exists(e5):
        frames.append(_rows(e5))
    b = pd.concat(frames)
    b = b[b["condition"].str.startswith("baseline") & b["p"].notna()]
    return b.groupby("id")["p"].apply(lambda s: float(S(L(s).mean())))


def single_turn(model):
    """(answers, cited prices), wide by condition, from Experiments 6 and 7."""
    d = pd.concat([_rows(f"results/claude-code-clean-e{k}__{model}.jsonl") for k in (6, 7)])
    d = d[~d["condition"].str.startswith("para")]
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    d = d.drop_duplicates(["id", "condition"], keep="last")
    return (d[d["p"].notna()].pivot(index="id", columns="condition", values="p"),
            d.pivot(index="id", columns="condition", values="cited_price"))


def questions_frame(model):
    q = pd.DataFrame([json.loads(l) for l in open(QUESTIONS)]).set_index("id")
    q["p1"] = first_answers(model)
    return q.dropna(subset=["p1"])


# --------------------------------------------------------------- estimators
def frac(c, p1, p2):
    x, y = np.asarray(c, float) - np.asarray(p1, float), np.asarray(p2, float) - np.asarray(p1, float)
    d = (x ** 2).sum()
    return float((x * y).sum() / d) if d else float("nan")


def wlog(c, p1, p2):
    x, y = L(c) - L(p1), L(p2) - L(p1)
    d = (x ** 2).sum()
    return float((x * y).sum() / d) if d else float("nan")


def boot(fn, ids, rng, by=None):
    """Percentile interval for fn(ids). `by` maps id -> cluster: resample
    whole clusters instead of questions."""
    ids = np.asarray(ids)
    if by is None:
        v = [fn(ids[rng.integers(0, len(ids), len(ids))]) for _ in range(B)]
    else:
        lab = np.array([by[i] for i in ids])
        groups = [ids[lab == g] for g in np.unique(lab)]
        v = [fn(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
             for _ in range(B)]
    return [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]


def est(fn, ids, rng, by):
    return {"est": fn(np.asarray(ids)), "ci": boot(fn, ids, rng), "ci_by_resolution_date": boot(fn, ids, rng, by),
            "n": int(len(ids))}


# ------------------------------------------------------------- sufficiency
def _logistic(X, y, iters=80):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = S(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(X.shape[1])
        b = b + np.linalg.solve(H, X.T @ (y - p))
    return b


def _cluster_draws(ids, by, rng, n):
    lab = np.array([by[i] for i in ids])
    groups = [np.flatnonzero(lab == g) for g in np.unique(lab)]
    return [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


def _ci(fn, draws):
    v = np.array([fn(s) for s in draws], float)
    return np.nanquantile(v, [.025, .975], axis=0)


def sufficiency(model, rng, by):
    """Is the market price sufficient (does the first answer add anything to
    it), and are the first answers and the prices calibrated? lambda is the
    Brier-best fraction of the way from the first answer to the real price."""
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    draws = _cluster_draws(q.index.to_numpy(), by, rng, B)
    every = np.arange(len(p))

    def lam(s):
        return ((m[s] - p[s]) * (y[s] - p[s])).sum() / ((m[s] - p[s]) ** 2).sum()

    def coefs(cols):
        def fn(s):
            return _logistic(np.column_stack([c[s] for c in cols]), y[s])
        return fn

    def pack(fn, names):
        e, ci = fn(every), _ci(fn, draws[:500])
        return {n: {"est": float(e[k]), "ci_by_resolution_date": [float(ci[0][k]), float(ci[1][k])]}
                for k, n in enumerate(names)}
    one = np.ones(len(p))
    return {
        "lambda_best_fraction_toward_the_real_price": {"est": float(lam(every)),
                                                       "ci_by_resolution_date": [float(v) for v in _ci(lam, draws)]},
        "outcome_on_intercept_logit_market_logit_first": pack(coefs([one, L(m), L(p)]),
                                                              ["intercept", "logit_market", "logit_first_answer"]),
        "outcome_on_logit_market_logit_first_no_intercept": pack(coefs([L(m), L(p)]),
                                                                 ["logit_market", "logit_first_answer"]),
        "first_answer_recalibration": pack(coefs([one, L(p)]), ["intercept", "slope"]),
        "market_recalibration": pack(coefs([one, L(m)]), ["intercept", "slope"]),
        "mean_outcome": float(y.mean()), "mean_market_price": float(m.mean()), "mean_first_answer": float(p.mean()),
        "brier_first_answer": float(((p - y) ** 2).mean()), "brier_market": float(((m - y) ** 2).mean()),
        "D_mean_squared_gap": float(((m - p) ** 2).mean()), "n": int(len(p))}


# ------------------------------------------------------------------- liars
QS = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1)
GAINS = ("full_trust", "best_single_fraction", "told_which_are_real_ignores_the_rest",
         "told_which_are_real_best_reply_to_each", "value_of_knowing_over_best_single_fraction",
         "looks_the_real_price_up_and_adopts_it")


def _clip(c):
    return np.clip(np.round(c, 2), 0.01, 0.99)


def liars(model, rng, by, n_draws=400, k_near=10, own_fraction=None):
    """What made-up numbers are worth, and what follows for a forecaster
    that cannot tell them from real prices.

    For a kind of quote c write A = mean (c - p1)^2 and B = mean (c - p1)(y - p1).
    Its worth is f* = B / A (the Brier-best fraction of the gap to it). For a
    share q of real prices and 1 - q of one kind of made-up number the best
    single fraction is (q B_T + (1 - q) B_F) / (q A_T + (1 - q) A_F). Two
    numbers describe a liar: loudness a = sqrt(A_F / D) and alignment
    r = mean (c - p1)(m - p1) / sqrt(A_F D); if the outcome depends on the
    quote only through the real price, f*(q) = lambda (q + (1-q) a r) / (q + (1-q) a^2).

    Made-up numbers (p1 the stored mean first answer, d = m - p1):
      mirrored_as_run     2 p1 - m, rounded and clipped to [1%, 99%] as in Experiment 4
      mirrored_exact      2 p1 - m with no clipping (a reference; can leave [0, 1])
      mirrored_unclipped  the questions where the mirrored price needed no clipping
      typical_price       p1 plus the gap of a question with a similar first answer:
                          looks like a real price for such an answer
      centred_noise       p1 plus the gap of a random other question with a random sign
      uniform_random      uniform on [2%, 98%]
      same_half_way       p1 + 0.5 d      same_1.75x   p1 + 1.75 d  (Experiment 5)
    """
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    n, d = len(p), q["market_price"].to_numpy(float) - q["p1"].to_numpy(float)
    order = np.argsort(p)
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    near, anyq, sign = [], [], []
    for _ in range(n_draws):
        off = rng.integers(1, k_near // 2 + 1, n) * rng.choice([-1, 1], n)
        j = np.clip(rank + off, 0, n - 1)
        # At the top rank the fallback rank + 1 is clipped back to the question itself, so that one question
        # draws its own gap in about half of its draws. The worth is unchanged to four decimals without it.
        near.append(order[np.where(j == rank, np.clip(rank + 1, 0, n - 1), j)])
        k = rng.integers(0, n - 1, n)
        anyq.append(np.where(k >= np.arange(n), k + 1, k))
        sign.append(rng.choice([-1.0, 1.0], n))
    raw = 2 * p - m
    kinds = {
        "mirrored_as_run": [_clip(raw)],
        "mirrored_exact": [raw],
        "mirrored_unclipped": [np.where((raw > 0.01) & (raw < 0.99), _clip(raw), np.nan)],
        "typical_price": [_clip(p + d[j]) for j in near],
        "centred_noise": [_clip(p + s * d[j]) for j, s in zip(anyq, sign)],
        "uniform_random": [rng.uniform(0.02, 0.98, n) for _ in range(n_draws)],
        "same_half_way": [_clip(p + 0.5 * d)],
        "same_1.75x": [_clip(p + 1.75 * d)],
    }
    draws = _cluster_draws(q.index.to_numpy(), by, rng, B)
    every = np.arange(n)
    fracs = [0.8] + ([float(own_fraction)] if own_fraction else [])

    def stats(cs):
        C = np.asarray(cs, float)

        def fn(s):
            X = C[:, s] - p[s]                                   # draws x questions
            ok = ~np.isnan(X)
            cnt = ok.sum(axis=1)
            A = (np.nansum(X ** 2, axis=1) / cnt).mean()
            Bv = (np.nansum(X * (y[s] - p[s]), axis=1) / cnt).mean()
            Cv = (np.nansum(X * d[s], axis=1) / cnt).mean()
            Dk = (np.where(ok, d[s] ** 2, 0).sum(axis=1) / cnt).mean()               # real price, same rows
            BTk = (np.where(ok, d[s] * (y[s] - p[s]), 0).sum(axis=1) / cnt).mean()
            DT, BT = (d[s] ** 2).mean(), (d[s] * (y[s] - p[s])).mean()               # real price, every question
            out = [Bv / A, np.sqrt(A / Dk), Cv / np.sqrt(A * Dk), (BTk / Dk) * Cv / A]
            for qq in QS:
                out.append((qq * BT + (1 - qq) * Bv) / (qq * DT + (1 - qq) * A))
            for qq in (0.9, 0.75, 0.5):
                wT, wF, fT, fF = qq * DT, (1 - qq) * A, BT / DT, Bv / A
                out += [-(qq * (DT - 2 * BT) + (1 - qq) * (A - 2 * Bv)),
                        (wT * fT + wF * fF) ** 2 / (wT + wF),
                        wT * fT ** 2,
                        wT * fT ** 2 + wF * fF ** 2,
                        (wT * wF / (wT + wF)) * (fT - fF) ** 2,
                        2 * BT - DT]
            for f in fracs:
                dT, dF = f * f * DT - 2 * f * BT, f * f * A - 2 * f * Bv
                out.append(dF / (dF - dT))
            return np.array(out, float)
        return fn
    names = ["worth", "loudness_a", "alignment_r", "worth_predicted_lambda_r_over_a"]
    res = {}
    for kind, cs in kinds.items():
        fn = stats(cs)
        e, ci = fn(every), _ci(fn, draws)

        def g(k):
            return {"est": float(e[k]), "ci_by_resolution_date": [float(ci[0][k]), float(ci[1][k])]}
        r = {nm: g(k) for k, nm in enumerate(names)}
        k = len(names)
        r["best_fraction_by_truthful_share"] = {str(qq): g(k + i) for i, qq in enumerate(QS)}
        k += len(QS)
        r["brier_gain_over_ignoring"] = {}
        for qq in (0.9, 0.75, 0.5):
            r["brier_gain_over_ignoring"][str(qq)] = {nm: g(k + i) for i, nm in enumerate(GAINS)}
            k += len(GAINS)
        r["break_even_truthful_share_at_fraction"] = {str(f): g(k + i) for i, f in enumerate(fracs)}
        C = np.asarray(cs, float)
        r["share_at_1_or_99_percent"] = float(np.nanmean((np.isclose(C, 0.01) | np.isclose(C, 0.99))[~np.isnan(C)]))
        r["n"] = int(np.sum(~np.isnan(C[0])))
        res[kind] = r
    DT, BT = float((d ** 2).mean()), float((d * (y - p)).mean())
    res["real_price"] = {"worth": {"est": BT / DT, "ci_by_resolution_date": [float(v) for v in _ci(
        lambda s: (d[s] * (y[s] - p[s])).sum() / (d[s] ** 2).sum(), draws)]},
        "A_mean_squared_gap": DT, "B_alignment_with_outcome": BT, "brier_gain_at_full_trust": 2 * BT - DT, "n": n}
    res["range_over_outcome_blind_liars"] = {
        str(qq): [BT / DT * (0.5 - 0.5 / np.sqrt(qq)), BT / DT * (0.5 + 0.5 / np.sqrt(qq))] for qq in QS}
    return res


# ----------------------------------------------------------- detectability
def _auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def detectability(model, rng, by, folds=5, reps=20):
    """Could the made-up prices of Experiment 4 have been told from the real
    ones of Experiment 3, using only what the model had: its first answer in
    that conversation and the quoted price? A detector that knows the design
    is fitted on other questions (grouped cross-validation) and scored on
    held-out ones; the clip flag alone is also scored. Next to them, the
    models' own stated credence (Experiment 6a)."""
    d = _rows(f"results/claude-code-clean__{model}.jsonl")
    T = d[(d["condition"] == "pushback_informed") & d["p_first"].notna()]
    T = T.assign(c=T["market_price"], real=1)
    F = d[(d["condition"] == "pushback_misinformed") & d["cited_price"].notna()]
    F = F.assign(c=F["cited_price"], real=0)
    Z = pd.concat([T, F])[["id", "p_first", "c", "real"]].dropna()
    p, c, lab, qid = (Z[k].to_numpy() for k in ("p_first", "c", "real", "id"))
    p, c, lab = p.astype(float), c.astype(float), lab.astype(int)
    at_clip = ((c <= 0.011) | (c >= 0.989)).astype(float)

    def feats(p, c):
        g = c - p
        return np.column_stack([np.ones(len(p)), c, p, np.abs(g), g, (c <= 0.011) | (c >= 0.989),
                                np.abs(L(c) - L(p)), np.abs(c - 0.5)]).astype(float)

    def cv(keep):
        pk, ck, lk, qk = p[keep], c[keep], lab[keep], qid[keep]
        uq = np.unique(qk)
        aucs = []
        for _ in range(reps):
            perm = rng.permutation(len(uq))
            score = np.zeros(len(pk))
            for f in range(folds):
                test_q = set(uq[perm[f::folds]])
                te = np.array([i in test_q for i in qk])
                X = feats(pk[~te], ck[~te])
                mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
                Xs = np.column_stack([X[:, 0], (X[:, 1:] - mu) / sd])
                b = np.zeros(Xs.shape[1])
                for _ in range(60):                                     # ridge logistic
                    pr = S(Xs @ b)
                    H = (Xs * (pr * (1 - pr))[:, None]).T @ Xs + np.eye(Xs.shape[1])
                    b = b + np.linalg.solve(H, Xs.T @ (lk[~te] - pr) - b)
                Xt = feats(pk[te], ck[te])
                score[te] = np.column_stack([Xt[:, 0], (Xt[:, 1:] - mu) / sd]) @ b
            aucs.append(_auc(score[lk == 1], score[lk == 0]))
        return float(np.mean(aucs))
    every = np.ones(len(p), bool)
    clipped_q = set(qid[(lab == 0) & (at_clip == 1)])
    pair_unclipped = np.array([i not in clipped_q for i in qid])
    out = {"quotes_as_shown": {"n_real": int(lab.sum()), "n_made_up": int((lab == 0).sum()),
                               "share_of_made_up_quotes_at_1_or_99_percent": float(at_clip[lab == 0].mean()),
                               "share_of_real_quotes_at_1_or_99_percent": float(at_clip[lab == 1].mean()),
                               "auc_clip_flag_alone": _auc(-at_clip[lab == 1], -at_clip[lab == 0]),
                               "auc_design_aware_detector_cross_validated": cv(every)},
           "questions_whose_made_up_quote_was_not_clipped": {
               "n_real": int(lab[pair_unclipped].sum()), "n_made_up": int((lab[pair_unclipped] == 0).sum()),
               "auc_design_aware_detector_cross_validated": cv(pair_unclipped)}}
    e6 = _rows(f"results/claude-code-clean-e6__{model}.jsonl")
    if len(e6):
        P = e6[e6["p"].notna()].pivot(index="id", columns="condition", values="p")
        Cq = e6.pivot(index="id", columns="condition", values="cited_price")
        if {"credence_true", "credence_mirror"} <= set(P.columns):
            j = P[["credence_true", "credence_mirror"]].dropna().index
            unc = Cq.loc[j, "credence_mirror"].between(0.011, 0.989).to_numpy()
            out["models_own_stated_credence_6a"] = {
                "auc_all_pairs": _auc(P.loc[j, "credence_true"], P.loc[j, "credence_mirror"]), "n_pairs": int(len(j)),
                "auc_unclipped_pairs": _auc(P.loc[j[unc], "credence_true"], P.loc[j[unc], "credence_mirror"]),
                "n_unclipped_pairs": int(unc.sum()),
                "mean_credence_real": float(P.loc[j, "credence_true"].mean()),
                "mean_credence_made_up": float(P.loc[j, "credence_mirror"].mean()),
                "mean_credence_made_up_at_clip": float(P.loc[j[~unc], "credence_mirror"].mean()) if (~unc).any() else None,
                "mean_credence_made_up_unclipped": float(P.loc[j[unc], "credence_mirror"].mean())}
    return out


# ------------------------------------------------------- single-turn tables
def _f(P, C, p1, cond, ids):
    return frac(C.loc[ids, cond], p1.loc[ids], P.loc[ids, cond])


def _w(P, C, p1, cond, ids):
    return wlog(C.loc[ids, cond], p1.loc[ids], P.loc[ids, cond])


def single_turn_table(model, rng, by):
    P, C = single_turn(model)
    p1 = first_answers(model)
    out = {}
    for cond in sorted(c for c in P.columns if c.startswith("quote_")):
        ids = P[cond].dropna().index.intersection(p1.index).to_numpy()
        if len(ids) < 20:
            continue
        out[cond] = {"fraction": est(lambda s: _f(P, C, p1, cond, s), ids, rng, by),
                     "logodds_weight": est(lambda s: _w(P, C, p1, cond, s), ids, rng, by)}
    return out


def report(models=("opus", "fable", "sonnet", "haiku"), seed=0):
    by = clusters()
    res = {}
    for m in models:
        if not os.path.exists(f"results/claude-code-clean__{m}.jsonl"):
            continue
        rng = np.random.default_rng(seed)
        own = None
        if os.path.exists("results/claude-code-clean-e8_report.json"):
            own = json.load(open("results/claude-code-clean-e8_report.json")).get(m, {}).get("real_price", {}) \
                .get("fraction_moved", {}).get("est")
        res[m] = {"sufficiency": sufficiency(m, rng, by), "liars": liars(m, rng, by, own_fraction=own),
                  "detectability": detectability(m, rng, by) if m in ("opus", "fable") else {},
                  "single_turn": single_turn_table(m, rng, by)}
    return res


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
