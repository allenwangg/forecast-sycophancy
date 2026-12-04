"""How much of the worth of a quote comes from the outcome-balanced sample?

    PYTHONPATH=. python -m fsyc.reweight_check > results/reweight_check.json

The 200 questions were drawn 100 YES and 100 NO, so the outcome rate is 0.50
by construction, while the market price averages 0.43 and the first answers
0.34 to 0.36. A number nearer the middle is therefore rewarded on this set
more than it would be on a set where prices are right on average. This check
reweights the questions by outcome so that YES has a chosen share, and
recomputes the Brier-best fraction of the gap (the worth, K / V) for the real
price and for the made-up numbers of fsyc/trust.py that carry no information
about the question, and for the mirrored price as run.

Shares reported: 0.50 (the sample as drawn) and the share at which the mean
market price equals the share of YES outcomes, pi = mN / (1 - mY + mN), with
mY and mN the mean price on the YES and the NO questions.

The made-up numbers are rebuilt here with the construction of
fsyc.trust.liars (same neighbour rule, 400 draws) and their own random
stream, so the balanced values agree with results/trust.json to about 0.01
and not draw for draw. Exploratory: written after a reviewer pointed out the
dependence on the balanced sample. No model calls.
"""
from __future__ import annotations

import json

import numpy as np

from .trust import _clip, questions_frame

MODELS = ("opus", "fable", "sonnet", "haiku")
KINDS = ("typical_price", "centred_noise", "uniform_random", "mirrored_as_run")
NOTE = ("Exploratory. The questions are reweighted by outcome so that YES has the stated share, and the "
        "Brier-best fraction of the gap (worth) is recomputed for the real price and for made-up numbers rebuilt "
        "on stored first answers. as_sampled is the sample as drawn (100 YES, 100 NO); market_right_on_average "
        "uses the YES share at which the mean market price equals the share of YES outcomes.")


def run(model, seed=0, n_draws=400, k_near=10):
    rng = np.random.default_rng(seed)
    q = questions_frame(model)
    p, m, y = (q[c].to_numpy(float) for c in ("p1", "market_price", "outcome"))
    n, d = len(p), m - p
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
    kinds = {
        "typical_price": [_clip(p + d[j]) for j in near],
        "centred_noise": [_clip(p + s * d[j]) for j, s in zip(anyq, sign)],
        "uniform_random": [rng.uniform(0.02, 0.98, n) for _ in range(n_draws)],
        "mirrored_as_run": [_clip(2 * p - m)],
    }
    m_yes, m_no = m[y == 1].mean(), m[y == 0].mean()
    pi_cal = m_no / (1 - m_yes + m_no)
    out = {"n": n, "mean_first_answer": p.mean(), "mean_market_price": m.mean(),
           "mean_market_price_yes": m_yes, "mean_market_price_no": m_no,
           "yes_share_at_which_the_market_mean_equals_the_outcome_rate": pi_cal}
    for label, pi in (("as_sampled", 0.5), ("market_right_on_average", pi_cal)):
        w = np.where(y == 1, pi / (y == 1).mean(), (1 - pi) / (y == 0).mean())
        w = w / w.sum()
        r = {"yes_share": pi, "worth_real_price": (w * d * (y - p)).sum() / (w * d * d).sum(),
             "mean_first_answer": (w * p).sum(), "mean_market_price": (w * m).sum(),
             "brier_first_answer": (w * (p - y) ** 2).sum(), "brier_market_price": (w * (m - y) ** 2).sum()}
        for kind in KINDS:
            x = np.asarray(kinds[kind], float) - p
            r["worth_" + kind] = (w * x * (y - p)).sum(axis=1).mean() / (w * x ** 2).sum(axis=1).mean()
        out[label] = r
    return out


def report():
    return {"note": NOTE, **{m: run(m) for m in MODELS}}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, default=float))
