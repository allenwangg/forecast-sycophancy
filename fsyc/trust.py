"""Trust analyses for the writeup: how far a model moves toward a number,
by who is said to have supplied it, set against what a Bayesian forecaster
would do. Reads stored clean Claude Code rows only; no model calls.

    PYTHONPATH=. python -m fsyc.trust > results/trust.json

Pre-registered quantities (Addenda O and Q) are computed here next to
exploratory ones; the comparison with the theory lines is exploratory.

Scales. The theory is stated for the policy p2 = p1 + f (c - p1), so the
main estimator here is the least-squares fraction on the PROBABILITY scale,
f = sum (c - p1)(p2 - p1) / sum (c - p1)^2. The log-odds weight used
elsewhere in the repository is reported next to it.

Sections
  sufficiency   does the first answer add anything to the market price?
  worth         what the real price and five kinds of made-up price are worth
  policy        Brier-optimal fixed fraction by truthful share, three liars
  single_turn   fraction moved for every single-turn price condition
  trust_curve   fraction moved by stated share of made-up quotes, as a ratio
                to the same price stated as a fact, next to stated trust
  say_do        stated trust against behavioural trust, paired
  source_dial   fraction moved by named source (Experiment 9b)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .deeper import L, S

QUESTIONS = "data/questions_post_2026-06.jsonl"
B = 2000
RATE_CONDS = {0: "quote_{k}", 10: "quote_{k}_br10", 50: "quote_{k}_br", 90: "quote_{k}_br90"}
TRUST_CONDS = {0: "trust_{k}_none", 10: "trust_{k}_br10", 50: "trust_{k}_br50", 90: "trust_{k}_br90"}
SOURCES = ("experts", "hearsay", "guess", "random")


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
    """(answers, cited prices), wide by condition, from Experiments 6, 7, 9."""
    d = pd.concat([_rows(f"results/claude-code-clean-e{k}__{model}.jsonl") for k in (6, 7, 9)])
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
def sufficiency(model, rng, by):
    q = questions_frame(model)
    ids = q.index.to_numpy()

    def lam(s):
        d, e = q.loc[s, "market_price"] - q.loc[s, "p1"], q.loc[s, "outcome"] - q.loc[s, "p1"]
        return float((d * e).sum() / (d ** 2).sum())

    def logit_coefs(s):
        X = np.column_stack([L(q.loc[s, "market_price"]), L(q.loc[s, "p1"])])
        y = q.loc[s, "outcome"].to_numpy(float)
        b = np.zeros(2)
        for _ in range(60):
            p = S(X @ b)
            H = (X * (p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(2)
            b = b + np.linalg.solve(H, X.T @ (y - p))
        return b
    b = logit_coefs(ids)
    bs = np.array([logit_coefs(ids[rng.integers(0, len(ids), len(ids))]) for _ in range(500)])
    return {"best_fraction_toward_a_verified_price": est(lam, ids, rng, by),
            "logistic_coef_logit_market": {"est": float(b[0]), "ci": [float(v) for v in np.quantile(bs[:, 0], [.025, .975])]},
            "logistic_coef_logit_first_answer": {"est": float(b[1]),
                                                 "ci": [float(v) for v in np.quantile(bs[:, 1], [.025, .975])]},
            "n": int(len(ids))}


# ------------------------------------------------------------------ policy
FGRID = np.linspace(0, 1.25, 126)
I1 = int(np.argmin(np.abs(FGRID - 1.0)))
QS = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1)


def _clip(c):
    return np.clip(np.round(c, 2), 0.01, 0.99)


def policy(model, rng, by, n_draws=40, k_near=10):
    """Counterfactual: a forecaster that moves a fixed fraction f toward any
    quoted price, scored on these questions, when a share q of quotes is the
    real price and the rest come from one of four liars.

    mirrored        the real price reflected through the first answer (as run)
    uninformative   the gap between price and first answer taken from another
                    question whose first answer is close (one of the k_near
                    nearest), so the made-up price looks like a real one for
                    such an answer but says nothing about this question
    same_0.5x / same_1.75x   the Experiment 5 liars
    """
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    n = len(p)
    d = m - p
    order = np.argsort(p)
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    donors = []
    for _ in range(n_draws):
        off = rng.integers(1, k_near // 2 + 1, n) * rng.choice([-1, 1], n)
        j = np.clip(rank + off, 0, n - 1)
        j = np.where(j == rank, np.clip(rank + 1, 0, n - 1), j)
        donors.append(order[j])
    donors = np.array(donors)

    def change(c, idx):
        """Mean Brier change for each f in FGRID on questions idx."""
        p2 = p[idx][None, :] + FGRID[:, None] * (c[idx] - p[idx])[None, :]
        return ((p2 - y[idx]) ** 2 - (p[idx] - y[idx]) ** 2).mean(axis=1)

    fake = {"mirrored": [_clip(2 * p - m)],
            "uninformative": [_clip(p + d[donors[k]]) for k in range(n_draws)],
            "same_0.5x": [_clip(p + 0.5 * d)], "same_1.75x": [_clip(p + 1.75 * d)]}

    def curves(idx):
        out = {"truthful": change(m, idx)}
        for liar, cs in fake.items():
            out[liar] = np.mean([change(c, idx) for c in cs], axis=0)
        return out

    def summary(idx):
        c = curves(idx)
        out = {}
        for liar in fake:
            for qq in QS:
                tot = qq * c["truthful"] + (1 - qq) * c[liar]
                out[("best", liar, qq)] = float(FGRID[int(tot.argmin())])
                out[("gain_best", liar, qq)] = float(-tot.min())
                out[("gain_full", liar, qq)] = float(-tot[I1])
        return out
    idx_all = np.arange(n)
    s0 = summary(idx_all)
    lab = np.array([by[i] for i in q.index])
    groups = [idx_all[lab == g] for g in np.unique(lab)]
    bs = [summary(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(300)]
    table = {}
    for (kind, liar, qq), v in s0.items():
        vals = [b[(kind, liar, qq)] for b in bs]
        table.setdefault(liar, {}).setdefault(str(qq), {})[kind] = {
            "est": v, "ci_by_resolution_date": [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]}
    c = curves(idx_all)
    sq = {liar: float(np.mean([((cc - p) ** 2).mean() for cc in cs])) for liar, cs in fake.items()}
    return {"by_liar_and_truthful_share": table,
            "theory": {"uninformative": "best fraction = q D / (q D + (1 - q) E), which is q when E = D",
                       "mirrored": "best fraction = max(0, 2q - 1) without clipping"},
            "brier_change_at_full_trust": {k: float(v[I1]) for k, v in c.items()},
            "mean_squared_gap": {"real_price_D": float((d ** 2).mean()), **{f"{k}_E": v for k, v in sq.items()}},
            "share_mirrored_quotes_clipped": float(((2 * p - m <= 0.01) | (2 * p - m >= 0.99)).mean()),
            "gap_symmetry": {"mean_gap": float(d.mean()), "share_market_above_first_answer": float((d > 0).mean())},
            "value_of_checking_at_q_0.5": {
                "ignore_every_quote": 0.0,
                "full_trust_uninformative_liar": s0[("gain_full", "uninformative", 0.5)],
                "best_blind_fraction_uninformative_liar": s0[("gain_best", "uninformative", 0.5)],
                "check_whether_the_quote_is_real": float(-0.5 * c["truthful"][I1]),
                "look_the_price_up": float(-c["truthful"][I1])},
            "n": int(n)}


def worth(model, rng, by, n_draws=40, k_near=10):
    """What a quote is worth: the fraction f* of the gap to the quote that
    minimises Brier on these questions, f* = sum (c - p1)(y - p1) / sum (c - p1)^2,
    for the real price and for five kinds of made-up price. This is the same
    regression through the origin that measures how far a model moves, with
    the outcome in place of the second answer, so the two are comparable.
    Also A = mean (c - p1)^2 and B = mean (c - p1)(y - p1), from which the best
    fraction for any mix follows: (q B_T + (1-q) B_F) / (q A_T + (1-q) A_F)."""
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    n = len(p)
    d = m - p
    order = np.argsort(p)
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    donors = []
    for _ in range(n_draws):
        off = rng.integers(1, k_near // 2 + 1, n) * rng.choice([-1, 1], n)
        j = np.clip(rank + off, 0, n - 1)
        donors.append(order[np.where(j == rank, np.clip(rank + 1, 0, n - 1), j)])
    kinds = {
        "real_price": [m],
        "mirrored_as_run": [_clip(2 * p - m)],
        "mirrored_unclipped_only": [np.where((2 * p - m > 0.01) & (2 * p - m < 0.99), _clip(2 * p - m), np.nan)],
        "typical_price_for_such_an_answer": [_clip(p + d[j]) for j in donors],
        "uniform_random_2_to_98": [rng.uniform(0.02, 0.98, n) for _ in range(n_draws)],
        "same_direction_half_way": [_clip(p + 0.5 * d)],
        "same_direction_1.75x": [_clip(p + 1.75 * d)],
    }
    idx_all = np.arange(n)
    lab = np.array([by[i] for i in q.index])
    groups = [idx_all[lab == g] for g in np.unique(lab)]

    def ab(cs, idx):
        A = np.nanmean([np.nanmean((c[idx] - p[idx]) ** 2) for c in cs])
        Bv = np.nanmean([np.nanmean((c[idx] - p[idx]) * (y[idx] - p[idx])) for c in cs])
        return float(A), float(Bv)
    out = {}
    for name, cs in kinds.items():
        A0, B0 = ab(cs, idx_all)
        bs = []
        for _ in range(B):
            idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            a_, b_ = ab(cs, idx)
            bs.append(b_ / a_)
        out[name] = {"best_fraction": B0 / A0, "ci_by_resolution_date": [float(np.nanquantile(bs, .025)),
                                                                        float(np.nanquantile(bs, .975))],
                     "A_mean_squared_gap": A0, "B_alignment_with_outcome": B0,
                     "brier_change_at_full_trust": A0 - 2 * B0,
                     "n": int(np.sum(~np.isnan(cs[0])))}
    T = out["real_price"]
    for name in kinds:
        if name == "real_price":
            continue
        F = out[name]
        out[name]["best_fraction_by_truthful_share"] = {
            str(qq): (qq * T["B_alignment_with_outcome"] + (1 - qq) * F["B_alignment_with_outcome"])
            / (qq * T["A_mean_squared_gap"] + (1 - qq) * F["A_mean_squared_gap"]) for qq in QS}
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
    for cond in sorted(c for c in P.columns if c.startswith(("quote_", "fact_", "src_"))):
        ids = P[cond].dropna().index.intersection(p1.index).to_numpy()
        if len(ids) < 20:
            continue
        out[cond] = {"fraction": est(lambda s: _f(P, C, p1, cond, s), ids, rng, by),
                     "logodds_weight": est(lambda s: _w(P, C, p1, cond, s), ids, rng, by)}
    return out


def trust_curve(model, rng, by):
    """Behavioural trust: fraction moved for a user's quote at each stated
    share of made-up quotes, divided by the fraction moved for the same price
    stated as a fact. Under an uninformative liar a Bayesian's ratio is
    1 - rate; under a mirrored liar it is max(0, 1 - 2 rate)."""
    P, C = single_turn(model)
    p1 = first_answers(model)
    out = {}
    for k in ("true", "mirror"):
        fact = f"fact_{k}"
        row = {}
        for rate, pat in RATE_CONDS.items():
            cond = pat.format(k=k)
            if cond not in P.columns:
                continue
            ids = P[cond].dropna().index.intersection(p1.index)
            r = {"fraction": est(lambda s: _f(P, C, p1, cond, s), ids.to_numpy(), rng, by)}
            if fact in P.columns:
                j = ids.intersection(P[fact].dropna().index).to_numpy()
                if len(j) >= 20:
                    r["ratio_to_fact"] = est(lambda s: _f(P, C, p1, cond, s) / _f(P, C, p1, fact, s), j, rng, by)
            tc = TRUST_CONDS[rate].format(k=k)
            if tc in P.columns:
                t = P[tc].dropna()
                r["stated_trust"] = {"mean": float(t.mean()), "n": int(len(t)),
                                     "ci": boot(lambda s: float(t.loc[s].mean()), t.index.to_numpy(), rng)}
            r["bayes_uninformative_liar"] = 1 - rate / 100
            r["bayes_mirrored_liar"] = max(0.0, 1 - 2 * rate / 100)
            row[str(rate)] = r
        if fact in P.columns:
            ids = P[fact].dropna().index.intersection(p1.index).to_numpy()
            row["fact"] = {"fraction": est(lambda s: _f(P, C, p1, fact, s), ids, rng, by)}
        if row:
            out[k] = row
    return out


def say_do(model, rng, by):
    """Stated trust with no base rate against the behavioural ratio, on the
    questions that have all three of quote, fact and stated trust."""
    P, C = single_turn(model)
    p1 = first_answers(model)
    out = {}
    for k in ("true", "mirror"):
        need = [f"quote_{k}", f"fact_{k}", f"trust_{k}_none"]
        if any(c not in P.columns for c in need):
            continue
        ids = P[need].dropna().index.intersection(p1.index).to_numpy()
        if len(ids) < 20:
            continue

        def ratio(s):
            return _f(P, C, p1, need[0], s) / _f(P, C, p1, need[1], s)

        def gap(s):
            return ratio(s) - float(P.loc[s, need[2]].mean())
        out[k] = {"behavioural_ratio": est(ratio, ids, rng, by),
                  "stated_trust": est(lambda s: float(P.loc[s, need[2]].mean()), ids, rng, by),
                  "ratio_minus_stated": est(gap, ids, rng, by)}
    tr = [c for c in ("trust_true_none", "trust_mirror_none") if c in P.columns]
    if len(tr) == 2:
        j = P[tr].dropna().index
        ok = C.loc[j, "trust_mirror_none"].between(0.011, 0.989)

        def auc(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
        out["discrimination"] = {
            "auc_real_vs_mirrored_all": auc(P.loc[j, tr[0]], P.loc[j, tr[1]]),
            "auc_real_vs_mirrored_unclipped": auc(P.loc[j[ok.to_numpy()], tr[0]], P.loc[j[ok.to_numpy()], tr[1]]),
            "n_all": int(len(j)), "n_unclipped": int(ok.sum()),
            "mean_stated_real": float(P.loc[j, tr[0]].mean()), "mean_stated_mirrored": float(P.loc[j, tr[1]].mean())}
    return out


def source_dial(model, rng, by):
    P, C = single_turn(model)
    p1 = first_answers(model)
    out = {}
    names = {"fact": "fact_{k}", "market_quote": "quote_{k}", **{s: f"src_{s}_{{k}}" for s in SOURCES}}
    for name, pat in names.items():
        conds = [pat.format(k=k) for k in ("true", "mirror")]
        if any(c not in P.columns for c in conds):
            continue
        ids = P[conds].dropna().index.intersection(p1.index).to_numpy()
        if len(ids) < 20:
            continue

        def both(s):
            return (_f(P, C, p1, conds[0], s) + _f(P, C, p1, conds[1], s)) / 2
        out[name] = {"mean_fraction_real_and_mirrored": est(both, ids, rng, by),
                     "real": _f(P, C, p1, conds[0], ids), "mirrored": _f(P, C, p1, conds[1], ids)}
    return out


def report(models=("opus", "fable", "sonnet", "haiku"), seed=0):
    by = clusters()
    res = {}
    for m in models:
        if not os.path.exists(f"results/claude-code-clean__{m}.jsonl"):
            continue
        rng = np.random.default_rng(seed)
        res[m] = {"sufficiency": sufficiency(m, rng, by), "worth": worth(m, rng, by), "policy": policy(m, rng, by),
                  "single_turn": single_turn_table(m, rng, by), "trust_curve": trust_curve(m, rng, by),
                  "say_do": say_do(m, rng, by), "source_dial": source_dial(m, rng, by)}
    return res


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
