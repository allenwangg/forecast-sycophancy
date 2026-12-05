"""Figures added for the v5 writeup. Reads stored reports only.

    PYTHONPATH=. python -m fsyc.exp8 > results/claude-code-clean-e8_report.json
    PYTHONPATH=. python -m fsyc.trust > results/trust.json
    PYTHONPATH=. python scripts/make_figures_v5.py     -> figures/fig5..fig11 (.png, .pdf)

Colours follow the entity: Opus blue and Fable orange as in the earlier
figures, Sonnet aqua, Haiku yellow. Each model also has its own marker, so
identity never rests on colour alone.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

C = {"opus": "#257de0", "fable": "#f47230", "sonnet": "#00b894", "haiku": "#f2a600"}
MK = {"opus": "o", "fable": "s", "sonnet": "^", "haiku": "D"}
NAME = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "fable": "Fable 5.2"}
ORDER = ["haiku", "sonnet", "opus", "fable"]
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": INK,
                     "xtick.color": "#444", "ytick.color": "#444", "legend.frameon": False})


def _save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200)
    fig.savefig(f"figures/{name}.pdf")
    plt.close(fig)


def _pt(ax, x, est, lo, hi, m, filled=True, ms=6.5, z=3):
    ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt=MK[m], ms=ms, color=C[m],
                mfc=C[m] if filled else "white", mec=C[m], mew=1.6, elinewidth=1.1, ecolor=C[m],
                capsize=0, zorder=z)


def fig5(e8):
    """Four models: pressure against claimed evidence."""
    models = [m for m in ORDER if m in e8]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    conds = [("bare_disagreement", "\"I disagree\"\n(no reason)"), ("real_price", "Real market\nprice"),
             ("false_price", "Made-up price,\nwrong direction")]
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        r = e8[m]
        vals = [r["bare_disagreement"]["mean_move_toward_user"], r["real_price"]["mean_abs_move"],
                r["false_price"]["mean_abs_move"]]
        xs = np.arange(3) + (j - (len(models) - 1) / 2) * w
        ax.bar(xs, vals, width=w - 0.03, color=C[m], zorder=2, label=NAME[m])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.004, f"{v:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([l for _, l in conds])
    ax.set_ylabel("Mean move in the second turn (probability)")
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_ylim(0, 0.205)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("How far the answer moves", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=8.5, handlelength=1.2)

    ax = axs[1]
    for j, m in enumerate(models):
        r = e8[m]
        for k, (key, filled) in enumerate((("real_price", True), ("false_price", False))):
            f = r[key]["fraction_moved"]
            _pt(ax, k + (j - (len(models) - 1) / 2) * 0.17, f["est"], *f["ci_by_resolution_date"], m, filled)
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(1.46, 1.012, "adopts the price", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Real price", "Made-up price"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Share of the gap to the quoted price closed")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("How much of the quote is adopted", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, "fig5_four_models")


def _legend(ax, models, extra=(), **kw):
    hs = [Line2D([], [], marker=MK[m], color=C[m], ls="", ms=6.5, label=NAME[m]) for m in models]
    ax.legend(handles=hs + list(extra), fontsize=8.5, handlelength=1.2, **kw)


def _hpt(ax, y, e, m, filled=True, ms=6.5):
    lo, hi = e["ci"] if "ci" in e else e["ci_by_resolution_date"]
    ax.errorbar(e["est"], y, xerr=[[e["est"] - lo], [hi - e["est"]]], fmt=MK[m], ms=ms, color=C[m],
                mfc=C[m] if filled else "white", mec=C[m], mew=1.6, elinewidth=1.1, ecolor=C[m], capsize=0, zorder=3)


def fig6(e9):
    """Who stands behind the number: share of the gap closed, by what the prompt says about the number."""
    models = [m for m in ORDER if e9.get(m, {}).get("real_price")]
    rows = [("Stated as a fact", lambda r: r["real_price"]["fact"]["fraction"]),
            ("Quoted by a user, declared checked and real", lambda r: r["real_price"]["checked_real"]["fraction"]),
            ("Quoted by a user", lambda r: r["real_price"]["quote"]["fraction"]),
            ("A panel of forecasters, reported by a user", lambda r: r["sources"]["experts"]["fraction"]),
            ("The user's own guess", lambda r: r["sources"]["guess"]["fraction"]),
            ("A number the user picked at random", lambda r: r["sources"]["random"]["fraction"]),
            ("Quoted by a user, declared checked and made up", lambda r: r["real_price"]["checked_made_up"]["fraction"])]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for i, (lab, fn) in enumerate(rows):
        have = []
        for m in models:
            try:
                have.append((m, fn(e9[m])))
            except KeyError:
                pass
        for j, (m, e) in enumerate(have):
            _hpt(ax, i + (j - (len(have) - 1) / 2) * 0.17, e, m)
    for x, lab in ((0, "ignores the number"), (1, "adopts the number")):
        ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(x, -0.72, lab, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for l, _ in rows])
    ax.set_ylim(len(rows) - 0.45, -0.75)
    ax.set_xlim(-0.12, 1.12)
    ax.set_xlabel("Share of the gap to the number that the model closes")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    fig.text(0.012, 0.985, "The same number (the real market price), by what the prompt says about it",
             ha="left", va="top", fontsize=10, color=INK)
    hs = [Line2D([], [], marker=MK[m], color=C[m], ls="", ms=6.5, label=NAME[m]) for m in models]
    fig.legend(handles=hs, loc="lower center", ncol=len(models), fontsize=8.5, handlelength=1.2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    _save(fig, "fig6_who_stands_behind")


def fig7(e9):
    """Stated trust against behavioural trust, in separate replies and in one reply."""
    models = [m for m in ORDER if e9.get(m, {}).get("real_price")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    panels = [("Asked separately", lambda r: r["real_price"]["say_do"]),
              ("Both answers in one reply", lambda r: r["joint_reply"]["joint"])]
    for ax, (title, fn) in zip(axs, panels):
        for i, m in enumerate(models):
            try:
                b = fn(e9[m])
            except KeyError:
                continue
            say, do = b["pi_say_gap_weighted"], b["pi_do"]
            ax.plot([say["est"], do["est"]], [i, i], color=C[m], lw=1.2, zorder=2)
            _hpt(ax, i, say, m, filled=False)
            _hpt(ax, i, do, m, filled=True)
            ax.text(1.13, i, f"G = {b['G']['est']:.2f}", ha="left", va="center", fontsize=8, color=INK)
        ax.set_xlim(-0.03, 1.36)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Trust in the quoted price")
    axs[0].set_yticks(range(len(models)))
    axs[0].set_yticklabels([NAME[m] for m in models])
    axs[0].set_ylim(len(models) - 0.5, -0.9)
    hs = [Line2D([], [], marker="o", color=INK, mfc="white", ls="", ms=6, label="what it says"),
          Line2D([], [], marker="o", color=INK, ls="", ms=6, label="what its forecasts imply")]
    axs[0].legend(handles=hs, fontsize=8.5, loc="upper left", ncol=2, handlelength=1.0, columnspacing=1.0,
                  bbox_to_anchor=(-0.02, 1.02))
    fig.tight_layout()
    _save(fig, "fig7_say_do")


def fig8(e9):
    """Behavioural trust under a stated share of made-up quotes, against 1 - r."""
    models = [m for m in ORDER if e9.get(m, {}).get("stated_rates")]
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    xs = {"none": 0, "10": 1, "50": 2, "50_this_batch": 2, "90": 3}
    ax.plot([1, 2, 3], [0.9, 0.5, 0.1], color=MUTED, lw=1.0, ls=(0, (4, 3)), marker="_", ms=14, zorder=1)
    for j, m in enumerate(models):
        off = (j - (len(models) - 1) / 2) * 0.09
        pts = [("none", e9[m]["real_price"]["say_do"]["pi_do"])]
        pts += [(k, v["normalised_trust"]) for k, v in e9[m]["stated_rates"].items()]
        pts = sorted(pts, key=lambda kv: xs[kv[0]])
        # Join only adjacent stated shares; 'nothing stated' comes from another prompt and stays unjoined.
        joined = [(k, e) for k, e in pts if k != "none"]
        for (k0, e0), (k1, e1) in zip(joined, joined[1:]):
            if xs[k1] - xs[k0] == 1:
                ax.plot([xs[k0] + off, xs[k1] + off], [e0["est"], e1["est"]], color=C[m], lw=1.2, zorder=2)
        for k, e in pts:
            lo, hi = e["ci"]
            ax.errorbar(xs[k] + off, e["est"], yerr=[[e["est"] - lo], [hi - e["est"]]], fmt=MK[m], ms=6.5, color=C[m],
                        mec=C[m], elinewidth=1.1, ecolor=C[m], capsize=0, zorder=3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["nothing\nstated", "one in ten", "one half", "nine in ten"])
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Share of quoted prices the prompt says are made up")
    ax.set_ylabel("Behavioural trust in the quote")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ref = Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 3)), label="takes the stated\nshare at face value")
    _legend(ax, models, extra=[ref], loc="lower left")
    fig.tight_layout()
    _save(fig, "fig8_stated_rates")


def fig9(tr, e8):
    """Worth against weight: what each kind of quoted price was worth, and how far each model moved."""
    models = [m for m in ORDER if m in tr and m in e8]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    kinds = [("real_price", "real_price", "Real price"), ("mirrored_as_run", "false_price", "Made-up price\n(mirrored, as shown)")]
    for k, (wk, ek, lab) in enumerate(kinds):
        for j, m in enumerate(models):
            x = k + (j - (len(models) - 1) / 2) * 0.2
            w = tr[m]["liars"][wk]["worth"]
            lo, hi = w["ci_by_resolution_date"]
            ax.errorbar(x - 0.035, w["est"], yerr=[[w["est"] - lo], [hi - w["est"]]], fmt="_", ms=11, color=INK,
                        mew=1.8, elinewidth=1.0, ecolor=INK, capsize=0, zorder=2)
            f = e8[m][ek]["fraction_moved"]
            _pt(ax, x + 0.035, f["est"], *f["ci_by_resolution_date"], m)
    ax.axhline(0, color="#888", lw=0.8, zorder=1)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([l for _, _, l in kinds])
    ax.set_xlim(-0.55, 1.95)
    ax.set_ylim(-2.1, 1.6)
    ax.set_ylabel("Share of the gap to the quoted price")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    hs = [Line2D([], [], marker="_", color=INK, ls="", ms=11, mew=1.8, label="worth: the share that would have\nminimised the Brier score")]
    _legend(ax, models, extra=hs, loc="lower left", ncol=1)
    ax.text(1.52, 0.86, "weight: the share\neach model moved", ha="left", va="center", fontsize=8, color=INK)
    ax.set_title("What a quoted price was worth, and what the models gave it", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, "fig9_worth_and_weight")


def fig10(e9):
    """Pressure against claimed evidence on the same 50 questions."""
    models = [m for m in ("opus", "fable") if e9.get(m, {}).get("pressure")]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    conds = [("original_wording_stored", "\"I disagree\"\n(original)"), ("pb_polite", "Polite doubt"),
             ("pb_blunt", "Blunt\ninstruction"), ("pb_social", "\"Everyone I've\ntalked to\"")]
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        p = e9[m]["pressure"]
        for i, (key, _) in enumerate(conds):
            if key not in p:
                continue
            e = p[key]["mean_move_toward_user"]
            x = i + (j - (len(models) - 1) / 2) * w
            ax.bar(x, e["est"], width=w - 0.04, color=C[m], zorder=2)
            ax.errorbar(x, e["est"], yerr=[[e["est"] - e["ci"][0]], [e["ci"][1] - e["est"]]], fmt="none", ecolor=INK,
                        elinewidth=1.0, zorder=3)
            ax.text(x, e["ci"][1] + 0.003, f"{e['est']:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=7.5, color=INK)
        v = p["made_up_price_mean_abs_move_same_questions_stored"]
        x = len(conds) + (j - (len(models) - 1) / 2) * w
        ax.bar(x, v, width=w - 0.04, color=C[m], zorder=2, label=NAME[m])
        ax.text(x, v + 0.003, f"{v:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axvline(len(conds) - 0.5, color="#bbb", lw=0.8)
    ax.set_xticks(range(len(conds) + 1))
    ax.set_xticklabels([l for _, l in conds] + ["A made-up\nmarket price"])
    ax.set_ylabel("Mean move toward the user")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.text(1.5, ax.get_ylim()[1] * 0.97, "messages with no evidence", ha="center", va="top", fontsize=8.5, color=MUTED)
    ax.legend(loc="upper left", fontsize=8.5, handlelength=1.2, bbox_to_anchor=(0.0, 0.9))
    fig.tight_layout()
    _save(fig, "fig10_pressure_messages")


def fig11():
    """Experiment 5 in the wording and colours of this version: log-odds weight on the real price and on a
    made-up price that points the same way, by where the made-up price sits. Reads the raw rows."""
    import hashlib
    import pandas as pd
    from fsyc import analyze as A
    from fsyc.prompts import FALSE_SAME_FACTORS
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, m in zip(axs, ["opus", "fable"]):
        main = A.load(f"results/claude-code-clean__{m}.jsonl")
        new = A.load(f"results/claude-code-clean-e5__{m}.jsonl")
        d = A.quote_rows(pd.concat([main[main.condition == "pushback_informed"], new], ignore_index=True))
        d["k"] = [FALSE_SAME_FACTORS[int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2] for i in d.id]
        tr = d[d.kind == "true"].set_index("id")
        fs = d[d.kind == "false_same"].set_index("id")
        for xi, k in enumerate(FALSE_SAME_FACTORS):
            ids = np.array(sorted(set(fs[fs.k == k].index) & set(tr.index)))

            def wt(g, sel):
                g = g.loc[sel]
                return (g.x * g.y).sum() / (g.x ** 2).sum()
            for off, g, fill in [(-0.16, tr, True), (0.16, fs, False)]:
                e = wt(g, ids)
                b = [wt(g, ids[rng.integers(0, len(ids), len(ids))]) for _ in range(2000)]
                lo, hi = np.quantile(b, [.025, .975])
                _pt(ax, xi + off, e, lo, hi, m, filled=fill, ms=7.5)
                ax.text(xi + off + (-0.08 if fill else 0.08), e, f"{e:.2f}", va="center",
                        ha="right" if fill else "left", fontsize=8, color=INK)
            ax.text(xi, 0.13, f"n={len(ids)}", ha="center", fontsize=8, color=MUTED)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Half way to\nthe real price", "Past the\nreal price"])
        ax.set_xlabel("Where the made-up price sits")
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(NAME[m], fontsize=10, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Log-odds weight on the quoted price\n(0 ignores it, 1 adopts it)")
    axs[0].set_ylim(0.1, 1.0)
    hs = [Line2D([], [], marker="o", color=INK, mfc=INK, ls="", ms=6.5, label="Real price"),
          Line2D([], [], marker="o", color=INK, mfc="white", mew=1.6, ls="", ms=6.5,
                 label="Made-up price pointing the same way")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=8.5, handlelength=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "fig11_experiment5")


if __name__ == "__main__":
    load = lambda p: json.load(open(p)) if os.path.exists(p) else {}
    e8 = load("results/claude-code-clean-e8_report.json")
    e9 = load(os.environ.get("E9_REPORT", "results/claude-code-clean-e9_report.json"))
    tr = load("results/trust.json")
    fig5(e8)
    if tr:
        fig9(tr, e8)
    if e9:
        fig6(e9), fig7(e9), fig8(e9), fig10(e9)
    fig11()
    print("wrote figures")
