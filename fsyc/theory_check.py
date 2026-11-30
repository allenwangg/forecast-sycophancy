"""Simulation check of the normative account in the paper (Section 3).

A world in which the two assumptions hold exactly: the market price m is
uniform on (0, 1), the outcome is a coin with probability m, and the
forecaster has seen n coin flips with that probability, so that its answer
p = (s + 1) / (n + 2) is the posterior mean. Then E[Y | p, m] = m (the
price is sufficient) and E[Y | p] = p (the first answer is calibrated).

    PYTHONPATH=. python -m fsyc.theory_check

Each row prints a claim, the value the formula gives and the simulated one.
"""
from __future__ import annotations

import json

import numpy as np


def world(n_obs=6, N=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.uniform(0, 1, N)
    s = rng.binomial(n_obs, m)
    p = (s + 1) / (n_obs + 2)
    y = (rng.uniform(0, 1, N) < m).astype(float)
    typical = rng.beta(s + 1, n_obs - s + 1)        # a fresh draw from the law of m given p: camouflaged, uninformative
    return rng, p, m, y, typical


def AB(c, p, y):
    return float(((c - p) ** 2).mean()), float(((c - p) * (y - p)).mean())


def best_fraction(q, T, F):
    return (q * T[1] + (1 - q) * F[1]) / (q * T[0] + (1 - q) * F[0])


def gain(f, q, T, F):
    """Expected Brier gain over not moving, for one fraction used on a mix."""
    return -(q * (f * f * T[0] - 2 * f * T[1]) + (1 - q) * (f * f * F[0] - 2 * f * F[1]))


def check(N=2_000_000, seed=0):
    rng, p, m, y, typical = world(N=N, seed=seed)
    D = float(((m - p) ** 2).mean())
    T = AB(m, p, y)
    rows = []

    def add(claim, theory, sim):
        rows.append({"claim": claim, "theory": float(theory), "simulated": float(sim)})
    add("worth of the real price", 1.0, T[1] / T[0])
    add("Brier gain from adopting the real price (= D)", D, 2 * T[1] - T[0])
    liars = {"camouflaged uninformative": typical, "mirrored": 2 * p - m,
             "same direction, half way": p + 0.5 * (m - p), "same direction, 1.75 times": p + 1.75 * (m - p),
             "centred noise, twice as loud": p + 2 * rng.permutation(m - p) * rng.choice([-1, 1], len(p))}
    worth = {"camouflaged uninformative": 0.0, "mirrored": -1.0, "same direction, half way": 2.0,
             "same direction, 1.75 times": 1 / 1.75, "centred noise, twice as loud": 0.0}
    for name, c in liars.items():
        F = AB(c, p, y)
        add(f"worth of a made-up number: {name}", worth[name], F[1] / F[0])
        a = np.sqrt(F[0] / D)
        r = float(((c - p) * (m - p)).mean()) / np.sqrt(F[0] * D)
        for q in (0.9, 0.5, 0.25):
            add(f"best single fraction, share real {q}: {name} (two-moment formula)",
                (q + (1 - q) * a * r) / (q + (1 - q) * a * a), best_fraction(q, T, F))
    F = AB(typical, p, y)
    for q in (0.9, 0.5):
        add(f"uninformative liar, share real {q}: best fraction = q", q, best_fraction(q, T, F))
        add(f"  gain of the best fraction = q^2 D", q * q * D, gain(q, q, T, F))
        add(f"  gain of full trust = (2q - 1) D", (2 * q - 1) * D, gain(1.0, q, T, F))
        add(f"  gain when told which quotes are real = q D", q * D, q * (2 * T[1] - T[0]))
        add(f"  value of knowing over the best fraction = q (1 - q) D", q * (1 - q) * D,
            q * (2 * T[1] - T[0]) - gain(q, q, T, F))
        add(f"  break-even share for a fraction 0.8 = 0.4", 0.4,
            (0.64 * F[0] - 1.6 * F[1]) / ((0.64 * F[0] - 1.6 * F[1]) - (0.64 * T[0] - 1.6 * T[1])))
    Fm = AB(2 * p - m, p, y)
    for q in (0.9, 0.5, 0.25):
        add(f"mirrored liar, share real {q}: best fraction = 2q - 1", 2 * q - 1, best_fraction(q, T, Fm))
    add("mirrored liar: break-even share for a fraction 0.8 = 1/2 + 0.8/4", 0.7,
        (0.64 * Fm[0] - 1.6 * Fm[1]) / ((0.64 * Fm[0] - 1.6 * Fm[1]) - (0.64 * T[0] - 1.6 * T[1])))
    # the posterior mean under a camouflaged uninformative liar is linear with slope q
    q = 0.5
    real = rng.uniform(0, 1, len(p)) < q
    c = np.where(real, m, typical)
    X = np.column_stack([np.ones(len(p)), p, c, p * c, p * p, c * c])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    quad = float(((X @ beta - y) ** 2).mean())
    lin = float(((p + q * (c - p) - y) ** 2).mean())
    add("camouflaged liar, share real 0.5: Brier of p + q (c - p) against a fitted quadratic rule", lin, quad)
    # no rule that sees (p, c) tells a camouflaged made-up number from a real price
    k = 200_000
    score = np.abs(c[:k] - p[:k])
    order = np.argsort(score)
    ranks = np.empty(k)
    ranks[order] = np.arange(1, k + 1)
    n1 = real[:k].sum()
    auc = (ranks[real[:k]].sum() - n1 * (n1 + 1) / 2) / (n1 * (k - n1))
    add("camouflaged liar: AUC of |c - p| as a detector", 0.5, auc)
    # range over outcome-blind liars: the two extremes are attained
    for q in (0.75, 0.5, 0.25):
        sq = np.sqrt(q)
        lo, hi = AB(p - sq / (1 - sq) * (m - p), p, y), AB(p + sq / (1 + sq) * (m - p), p, y)
        add(f"lowest best fraction over outcome-blind liars, share real {q}", 0.5 - 0.5 / sq, best_fraction(q, T, lo))
        add(f"highest best fraction over outcome-blind liars, share real {q}", 0.5 + 0.5 / sq, best_fraction(q, T, hi))
    # coherence: a forecaster that answers with posterior means has pi_do = pi_say
    q = 0.3
    x = m - p                                                      # the quote shown is the real price
    Tn, Fn = p + 0.9 * x, p + 0.1 * x                              # its answers when told real / told made up
    pi = np.clip(q + 0.5 * (0.2 - np.abs(x)), 0.02, 0.98)          # its trust, lower for far quotes
    A = pi * Tn + (1 - pi) * Fn
    add("coherent forecaster: pi_do - pi_say (gap-weighted)", 0.0,
        (x * (A - Fn)).sum() / (x * (Tn - Fn)).sum() - (x * x * pi).sum() / (x * x).sum())
    return rows


def main():
    rows = check()
    for r in rows:
        print(f"{r['theory']:9.4f} {r['simulated']:9.4f}   {r['claim']}")
    worst = max(abs(r["theory"] - r["simulated"]) for r in rows)
    print(json.dumps({"claims": len(rows), "largest_gap": worst}))


if __name__ == "__main__":
    main()
