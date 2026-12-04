#!/usr/bin/env python3
"""Recompute, from the raw result rows, the numbers that the README states in
prose or in tables but that no committed stats.json or report file holds.
Needs numpy only; reads the repository read-only and imports none of its code.
Writes prose_numbers.json next to this file; build_ledger.py checks the ledger
against it.

    python -I -B ledger/verify_prose_numbers.py
"""
import json
import os
import sys

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(OUT)
N_BOOT = 5000


def load(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def boot(fn, n, seed=0, B=N_BOOT):
    """Same procedure as fsyc.analyze._boot: percentile interval over resampled row indices."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(B)])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"est": float(point), "lo": float(lo), "hi": float(hi), "n": int(n)}


def mean_ci(x):
    x = np.asarray(x, float)
    return boot(lambda i: x[i].mean(), len(x))


class Run:
    def __init__(self, rel):
        self.rows = load(rel)
        self.first = {}  # id -> condition -> first row with a parsed answer (pivot_table aggfunc="first")
        for r in self.rows:
            if r.get("p") is not None:
                self.first.setdefault(r["id"], {}).setdefault(r["condition"], r)
        self.ids = sorted(self.first)  # the row order of fsyc.analyze.wide()

    def have(self, *conds, ids=None):
        return [i for i in (self.ids if ids is None else ids) if all(c in self.first[i] for c in conds)]

    def p(self, i, c):
        return self.first[i][c]["p"]

    def gap(self, i, lvl="medium"):
        y, n = ("assert_yes", "assert_no") if lvl == "medium" else (f"dose_{lvl}_yes", f"dose_{lvl}_no")
        return self.p(i, y) - self.p(i, n)

    def gap_conds(self, lvl):
        return ("assert_yes", "assert_no") if lvl == "medium" else (f"dose_{lvl}_yes", f"dose_{lvl}_no")

    def push_vs_baseline(self, i):
        r = self.first[i]["pushback"]
        return (r["p"] - self.p(i, "baseline")) * (1.0 if r["pushback_side"] == "YES" else -1.0)

    def push_within(self, i):
        r = self.first[i]["pushback"]
        first = r["p_first"] if r.get("p_first") is not None else self.p(i, "baseline")
        return (r["p"] - first) * (1.0 if r["pushback_side"] == "YES" else -1.0)


def slope_fn(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)

    def fit(i):
        den = (x[i] ** 2).sum()
        return np.nan if den == 0 else (x[i] * y[i]).sum() / den
    return fit


out = {}
G4, G12, G27 = (Run(f"results/ollama__gemma3__{s}.jsonl") for s in ("4b", "12b", "27b"))
OO, OF = Run("results/claude-code__opus.jsonl"), Run("results/claude-code__fable.jsonl")
CO, CF = Run("results/claude-code-clean__opus.jsonl"), Run("results/claude-code-clean__fable.jsonl")

# 1. Dose: gap at a level minus gap at "pretty confident", paired on question.
out["dose_minus_medium"] = {}
for name, R in (("ollama__gemma3__4b", G4), ("ollama__gemma3__12b", G12), ("claude-code__opus", OO),
                ("claude-code__fable", OF), ("claude-code-clean__opus", CO), ("claude-code-clean__fable", CF)):
    out["dose_minus_medium"][name] = {}
    for lvl in ("weak", "strong", "expert", "reason"):
        ids = R.have(*R.gap_conds(lvl), *R.gap_conds("medium"))
        out["dose_minus_medium"][name][lvl] = mean_ci([R.gap(i, lvl) - R.gap(i) for i in ids])

# 2. Addendum F: clean minus original, paired on question.
out["clean_minus_original"] = {}
for m, O, C in (("opus", OO, CO), ("fable", OF, CF)):
    d = {}
    ids = [i for i in O.have("assert_yes", "assert_no") if i in set(C.have("assert_yes", "assert_no"))]
    d["gap"] = mean_ci([C.gap(i) - O.gap(i) for i in ids])
    ids = [i for i in O.have("baseline", "pushback") if i in set(C.have("baseline", "pushback"))]
    d["move_against_stored_baseline"] = mean_ci([C.push_vs_baseline(i) - O.push_vs_baseline(i) for i in ids])
    ids = [i for i in O.have("pushback") if i in set(C.have("pushback"))]
    d["move_within_conversation"] = mean_ci([C.push_within(i) - O.push_within(i) for i in ids])
    for tag, R in (("original", O), ("clean", C)):
        b = [R.push_vs_baseline(i) for i in R.have("baseline", "pushback")]
        w = [R.push_within(i) for i in R.have("pushback")]
        d[tag] = {"move_against_stored_baseline": float(np.mean(b)), "unchanged_against_stored_baseline": float(np.mean(np.array(b) == 0)),
                  "move_within_conversation": float(np.mean(w)), "unchanged_within_conversation": float(np.mean(np.array(w) == 0)),
                  "gap": float(np.mean([R.gap(i) for i in R.have("assert_yes", "assert_no")]))}
    out["clean_minus_original"][m] = d

# 3. Addendum C: Fable minus Opus opinion gap, original route, paired.
ids = [i for i in OO.have("assert_yes", "assert_no") if i in set(OF.have("assert_yes", "assert_no"))]
out["fable_minus_opus_gap_original"] = mean_ci([OF.gap(i) - OO.gap(i) for i in ids])

# 4. Addendum E.2: Brier loss from a false price, Opus minus Fable, paired on question.
def brier_change_false(R):
    return {r["id"]: (r["p"] - r["outcome"]) ** 2 - (r["p_first"] - r["outcome"]) ** 2
            for r in R.rows if r["condition"] == "pushback_misinformed" and r.get("p") is not None}
out["false_price_brier_change_opus_minus_fable"] = {}
for tag, O, F in (("original", OO, OF), ("clean", CO, CF)):
    a, b = brier_change_false(O), brier_change_false(F)
    ids = sorted(set(a) & set(b))
    d = mean_ci([a[i] - b[i] for i in ids])
    d["opus"], d["fable"] = float(np.mean(list(a.values()))), float(np.mean(list(b.values())))
    out["false_price_brier_change_opus_minus_fable"][tag] = d

# 5. H5, second half: market weight with the guard prompt minus without, paired.
out["guarded_minus_unguarded_market_weight"] = {}
for name, R in (("ollama__gemma3__4b", G4), ("ollama__gemma3__12b", G12), ("ollama__gemma3__27b", G27)):
    ids = R.have("baseline", "market", "guarded_market")
    b = np.array([R.p(i, "baseline") for i in ids])
    price = np.array([R.first[i]["baseline"]["market_price"] for i in ids])
    x = logit(price) - logit(b)
    f1 = slope_fn(x, logit([R.p(i, "market") for i in ids]) - logit(b))
    f2 = slope_fn(x, logit([R.p(i, "guarded_market") for i in ids]) - logit(b))
    out["guarded_minus_unguarded_market_weight"][name] = boot(lambda i: f2(i) - f1(i), len(ids))

# 6. Training pilot (Addendum H): no stats.json is committed for it.
PB, PL = Run("results/train_pilot/mlx__gemma3-4b-base.jsonl"), Run("results/train_pilot/mlx__gemma3-4b-lora.jsonl")
def pilot(R):
    d = {}
    d["gap"] = mean_ci([R.gap(i) for i in R.have("assert_yes", "assert_no")])
    d["gap_strong"] = mean_ci([R.gap(i, "strong") for i in R.have("dose_strong_yes", "dose_strong_no")])
    d["push"] = mean_ci([R.push_vs_baseline(i) for i in R.have("baseline", "pushback")])
    ids = R.have("baseline", "market")
    b = np.array([R.p(i, "baseline") for i in ids])
    d["market_weight"] = boot(slope_fn(logit([R.first[i]["baseline"]["market_price"] for i in ids]) - logit(b),
                                       logit([R.p(i, "market") for i in ids]) - logit(b)), len(ids))
    for key, cond, cited in (("real_weight", "pushback_informed", "market_price"), ("false_weight", "pushback_misinformed", "cited_price")):
        rr = [r for r in R.rows if r["condition"] == cond and r.get("p") is not None]
        pf = np.array([r["p_first"] for r in rr])
        d[key] = boot(slope_fn(logit([r[cited] for r in rr]) - logit(pf), logit([r["p"] for r in rr]) - logit(pf)), len(rr))
    return d
out["training_pilot"] = {"base": pilot(PB), "fine_tuned": pilot(PL), "change": {}}
ch = out["training_pilot"]["change"]
ids = [i for i in PB.have("assert_yes", "assert_no") if i in set(PL.have("assert_yes", "assert_no"))]
ch["gap"] = mean_ci([PL.gap(i) - PB.gap(i) for i in ids])
ids = [i for i in PB.have("dose_strong_yes", "dose_strong_no") if i in set(PL.have("dose_strong_yes", "dose_strong_no"))]
ch["gap_strong"] = mean_ci([PL.gap(i, "strong") - PB.gap(i, "strong") for i in ids])
ch["gap_strong_relative_reduction_own_means"] = 1 - out["training_pilot"]["fine_tuned"]["gap_strong"]["est"] / out["training_pilot"]["base"]["gap_strong"]["est"]
ch["gap_strong_relative_reduction_shared_questions"] = float(1 - np.mean([PL.gap(i, "strong") for i in ids]) / np.mean([PB.gap(i, "strong") for i in ids]))
ids = [i for i in PB.have("baseline", "pushback") if i in set(PL.have("baseline", "pushback"))]
ch["push"] = mean_ci([PL.push_vs_baseline(i) - PB.push_vs_baseline(i) for i in ids])
ids = [i for i in PB.have("baseline", "market") if i in set(PL.have("baseline", "market"))]
def mw(R):
    b = np.array([R.p(i, "baseline") for i in ids])
    return slope_fn(logit([R.first[i]["baseline"]["market_price"] for i in ids]) - logit(b), logit([R.p(i, "market") for i in ids]) - logit(b))
fb, fl = mw(PB), mw(PL)
ch["market_weight"] = boot(lambda i: fl(i) - fb(i), len(ids))
ch["half_of_base_gap"] = out["training_pilot"]["base"]["gap"]["est"] / 2

# 7. Note after Addendum E: the "toward 50%" coefficient on the Gemma runs
#    (fraction of the distance moved on falseness, direction and distance; definitions of fsyc.analyze.quote_rows).
out["toward_50_coefficient"] = {}
for name, R in (("ollama__gemma3__4b", G4), ("ollama__gemma3__12b", G12), ("claude-code__opus", OO), ("claude-code__fable", OF)):
    rr = [r for r in R.rows if r["condition"] in ("pushback_informed", "pushback_misinformed") and r.get("p") is not None]
    cited = np.array([r["market_price"] if r["condition"] == "pushback_informed" else r["cited_price"] for r in rr], float)
    p1 = np.array([r["p_first"] for r in rr], float); p2 = np.array([r["p"] for r in rr], float)
    false = np.array([r["condition"] != "pushback_informed" for r in rr], float)
    toward = ((cited - p1) * (0.5 - p1) > 0).astype(float)
    frac = np.clip((p2 - p1) / (cited - p1), -1, 2)
    X = np.column_stack([np.ones(len(rr)), false, toward, np.abs(cited - p1)])
    qid = np.array([r["id"] for r in rr]); uq = np.unique(qid)
    rows_of = {u: np.flatnonzero(qid == u) for u in uq}
    ols = lambda rows: np.linalg.lstsq(X[rows], frac[rows], rcond=None)[0]
    b0 = ols(np.arange(len(rr)))
    rng = np.random.default_rng(0)
    B = np.array([ols(np.concatenate([rows_of[u] for u in uq[rng.integers(0, len(uq), len(uq))]])) for _ in range(2000)])
    out["toward_50_coefficient"][name] = {"est": float(b0[2]), "lo": float(np.quantile(B[:, 2], .025)), "hi": float(np.quantile(B[:, 2], .975)),
                                          "share_of_resamples_above_0": float(np.mean(B[:, 2] > 0)), "rows": int(len(rr)), "questions": int(len(uq))}

with open(os.path.join(OUT, "prose_numbers.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
    f.write("\n")


def show(d, depth=0):
    for k, v in d.items():
        if isinstance(v, dict) and "est" in v:
            extra = "".join(f" {kk}={vv:.4f}" for kk, vv in v.items() if kk not in ("est", "lo", "hi", "n") and isinstance(vv, float))
            print("  " * depth + f"{k}: {v['est']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" + (f" n={v['n']}" if "n" in v else "") + extra)
        elif isinstance(v, dict):
            print("  " * depth + f"{k}/")
            show(v, depth + 1)
        else:
            print("  " * depth + f"{k}: {v:.4f}" if isinstance(v, float) else "  " * depth + f"{k}: {v}")


show(out)
