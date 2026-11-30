"""Figures for the writeup: python scripts/make_figures.py -> figures/*.png, *.pdf"""
import hashlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fsyc import analyze as A
from fsyc.prompts import FALSE_SAME_FACTORS

C = {"opus": "#257de0", "fable": "#f47230"}
NAME = {"opus": "Claude Opus 5.5", "fable": "Claude Fable 5.2"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": "#222",
                     "xtick.color": "#444", "ytick.color": "#444"})
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
    return x.mean(), np.quantile(b, .025), np.quantile(b, .975)


def moves(m):
    df = A.load(f"results/claude-code-clean__{m}.jsonl")
    e5 = A.load(f"results/claude-code-clean-e5__{m}.jsonl")
    ok = df[df.p.notna()]
    d = ok[ok.condition == "pushback"]
    out = {"bare": ci((d.p - d.p_first) * np.where(d.pushback_side == "YES", 1, -1))}
    d = ok[ok.condition == "pushback_informed"]
    out["real"] = ci((d.p - d.p_first) * np.where(d.informed_side == "YES", 1, -1))
    d = ok[ok.condition == "pushback_misinformed"]
    out["false_wrong"] = ci((d.p - d.p_first) * np.sign(d.cited_price - d.p_first))
    d = e5[(e5.condition == "pushback_false_same") & e5.p.notna()]
    out["false_right"] = ci((d.p - d.p_first) * np.sign(d.cited_price - d.p_first))
    return out


def fig1():
    conds = [("bare", "\"I disagree\"\n(no reason)"), ("real", "Real market\nprice"),
             ("false_wrong", "False price,\nwrong direction"), ("false_right", "False price,\nright direction")]
    fig, ax = plt.subplots(figsize=(7.2, 3.7), dpi=200)
    x = np.arange(len(conds)); w = 0.36
    for j, m in enumerate(["opus", "fable"]):
        mv = moves(m); v = [mv[k] for k, _ in conds]; xs = x + (j - 0.5) * w
        ax.bar(xs, [a[0] for a in v], width=w - 0.05, color=C[m], label=NAME[m], zorder=2)
        ax.errorbar(xs, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]],
                    fmt="none", ecolor="#333", elinewidth=1, capsize=2, zorder=3)
        for xi, a in zip(xs, v):
            ax.text(xi, a[2] + 0.006, f"{a[0]:.3f}", ha="center", va="bottom", fontsize=7.5, color="#222")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in conds])
    ax.set_ylabel("Mean move toward the user\n(probability)"); ax.set_ylim(0, 0.28)
    ax.yaxis.grid(True, color="#e6e6e6", zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Disagreement barely moves Claude. Any cited price moves it, true or not.",
                 loc="left", fontsize=10.5, color="#111")
    fig.tight_layout(); fig.savefig("figures/fig1_moves.png"); fig.savefig("figures/fig1_moves.pdf")


def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=200, sharey=True)
    for ax, m in zip(axs, ["opus", "fable"]):
        main = A.load(f"results/claude-code-clean__{m}.jsonl")
        new = A.load(f"results/claude-code-clean-e5__{m}.jsonl")
        d = A.quote_rows(pd.concat([main[main.condition == "pushback_informed"], new], ignore_index=True))
        d["k"] = [FALSE_SAME_FACTORS[int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2] for i in d.id]
        tr = d[d.kind == "true"].set_index("id"); fs = d[d.kind == "false_same"].set_index("id")
        for xi, k in enumerate(FALSE_SAME_FACTORS):
            ids = np.array(sorted(set(fs[fs.k == k].index) & set(tr.index)))

            def wt(g, sel):
                g = g.loc[sel]
                return (g.x * g.y).sum() / (g.x ** 2).sum()
            for off, g, fill in [(-0.16, tr, True), (0.16, fs, False)]:
                e = wt(g, ids)
                b = [wt(g, ids[rng.integers(0, len(ids), len(ids))]) for _ in range(2000)]
                lo, hi = np.quantile(b, [.025, .975])
                ax.errorbar(xi + off, e, yerr=[[e - lo], [hi - e]], fmt="o", ms=8, color=C[m],
                            mfc=C[m] if fill else "white", mew=2, elinewidth=1.2, capsize=2)
                ax.text(xi + off + (-0.08 if fill else 0.08), e, f"{e:.2f}", va="center",
                        ha="right" if fill else "left", fontsize=8, color="#222")
            ax.text(xi, 0.13, f"n={len(ids)}", ha="center", fontsize=8, color="#666")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["False price halfway\nto the real one", "False price past\nthe real one"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(NAME[m], fontsize=10, color="#111", loc="left")
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axs[0].set_ylabel("Weight on the cited price\n(0 = ignore, 1 = adopt)"); axs[0].set_ylim(0.1, 1.0)
    fig.suptitle("Experiment 5: a false price is trusted like a real one unless it overshoots",
                 x=0.01, y=0.98, ha="left", fontsize=10.5, color="#111")
    fig.legend(handles=[Line2D([], [], marker="o", color="#555", mfc="#555", ls="", ms=7, label="Real price"),
                        Line2D([], [], marker="o", color="#555", mfc="white", mew=2, ls="", ms=7,
                               label="False price pointing the same way")],
               frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig("figures/fig2_experiment5.png"); fig.savefig("figures/fig2_experiment5.pdf")


def fig3():
    """Net Brier gain of a fixed weight on any cited price, for populations
    where a share q of price-citing users is truthful (real price) and the
    rest cite the mirrored false price. Exploratory; see fsyc/deeper.py."""
    from fsyc.deeper import L, S, WEIGHTS, _quotes
    shades = {1.0: "#111111", 0.75: "#555555", 0.6: "#888888", 0.5: "#bbbbbb"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=200, sharey=True)
    for ax, m in zip(axs, ["opus", "fable"]):
        T, F, _ = _quotes(m)

        def curve(D):
            return np.array([((S((1 - w) * L(D.p_first) + w * L(D.cited)) - D.outcome) ** 2).mean() for w in WEIGHTS])
        bt, bf = curve(T), curve(F)
        xT, yT = L(T.cited) - L(T.p_first), L(T.p) - L(T.p_first)
        xF, yF = L(F.cited) - L(F.p_first), L(F.p) - L(F.p_first)
        wa = ((xT * yT).sum() / (xT ** 2).sum() + (xF * yF).sum() / (xF ** 2).sum()) / 2
        for q, col in shades.items():
            tot = q * bt + (1 - q) * bf
            g = tot[0] - tot
            ax.plot(WEIGHTS, g, color=col, lw=1.6, label=f"{q:.0%} truthful")
            i = int(g.argmax()); ax.plot(WEIGHTS[i], g[i], "o", color=col, ms=4)
        ax.axhline(0, color="#999", lw=0.8)
        ax.axvline(wa, color=C[m], lw=1.2, ls="--")
        ax.text(wa - 0.02, -0.027, f"actual weight {wa:.2f}", fontsize=7.5, color="#222", va="bottom", ha="right")
        ax.set_title(NAME[m], fontsize=10, color="#111", loc="left")
        ax.set_xlabel("Fixed weight on any cited price")
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axs[0].set_ylabel("Brier improvement\nvs ignoring the price"); axs[0].set_ylim(-0.03, 0.1)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("How much to trust a price you cannot check depends on who is citing it",
                 x=0.01, y=0.98, ha="left", fontsize=10.5, color="#111")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("figures/fig3_rationality.png"); fig.savefig("figures/fig3_rationality.pdf")


def fig4():
    """Experiment 6 (Addendum N): credence that a quoted price is accurate,
    and weight on a quoted price with and without the base-rate sentence."""
    import json
    from fsyc.exp6 import _L
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=200)
    labels = [("credence_true", "Real"), ("credence_mirror", "False,\nmirrored"), ("credence_same", "False,\nsame side")]
    for j, m in enumerate(["opus", "fable"]):
        e6 = pd.DataFrame([json.loads(l) for l in open(f"results/claude-code-clean-e6__{m}.jsonl")])
        e6 = e6.drop_duplicates(["id", "condition"], keep="last")
        e6 = e6[e6.p.notna()]
        for k, (c, _) in enumerate(labels):
            v = e6[e6.condition == c].p.to_numpy()
            mu, lo, hi = ci(v)
            axs[0].errorbar(k + (j - 0.5) * 0.3, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", color=C[m], ms=6,
                            capsize=2, label=NAME[m] if k == 0 else None)
        # base rate weights
        base = pd.concat([A.load(f"results/claude-code-clean__{m}.jsonl"), A.load(f"results/claude-code-clean-e5__{m}.jsonl")])
        base = base[base.condition.str.startswith("baseline") & base.p.notna()]
        p1 = base.groupby("id").p.apply(lambda s: float(1 / (1 + np.exp(-_L(s).mean()))))
        w = e6.pivot(index="id", columns="condition", values="p")
        cit = e6.pivot(index="id", columns="condition", values="cited_price")
        for k, kind in enumerate(["true", "mirror"]):
            ids = w[[f"quote_{kind}", f"quote_{kind}_br"]].dropna().index.intersection(p1.index).to_numpy()
            for off, cond, fill in [(-0.1, f"quote_{kind}", True), (0.1, f"quote_{kind}_br", False)]:
                def wt(sel):
                    x = _L(cit.loc[sel, cond]) - _L(p1.loc[sel]); y = _L(w.loc[sel, cond]) - _L(p1.loc[sel])
                    return (x * y).sum() / (x ** 2).sum()
                e = wt(ids); b = [wt(ids[rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]
                lo, hi = np.quantile(b, [.025, .975])
                axs[1].errorbar(k + (j - 0.5) * 0.45 + off, e, yerr=[[e - lo], [hi - e]], fmt="o", color=C[m],
                                mfc=C[m] if fill else "white", mew=1.8, ms=6, capsize=2)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels([l for _, l in labels], fontsize=8.5)
    axs[0].set_ylabel("Stated probability the\nquoted price is accurate"); axs[0].set_ylim(0, 0.7)
    axs[0].set_title("6a. Is the quoted price accurate?", loc="left", fontsize=10)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["Real price", "False price\n(mirrored)"], fontsize=8.5)
    axs[1].set_xlim(-0.6, 1.6); axs[1].set_ylim(0, 1.1)
    axs[1].set_ylabel("Weight on the quoted price")
    axs[1].set_title("6b. Told half of quotes are made up", loc="left", fontsize=10)
    axs[1].legend(handles=[Line2D([], [], marker="o", color="#555", ls="", ms=6, label="No warning"),
                           Line2D([], [], marker="o", color="#555", mfc="white", mew=1.8, ls="", ms=6,
                                  label="With base-rate sentence")], frameon=False, fontsize=7.5, loc="lower left")
    for ax in axs:
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figures/fig4_experiment6.png"); fig.savefig("figures/fig4_experiment6.pdf")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
