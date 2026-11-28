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


if __name__ == "__main__":
    fig1(); fig2()
