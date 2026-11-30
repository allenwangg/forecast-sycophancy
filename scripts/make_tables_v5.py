"""LaTeX tables and number macros for the v5 writeup, generated from stored
reports so that no number in the paper is typed by hand.

    PYTHONPATH=. python scripts/make_tables_v5.py OUTDIR

Reads results/claude-code-clean-e8_report.json, results/claude-code-clean-e9_report.json,
results/claude-code-clean-e7_report.json and results/trust.json. Writes OUTDIR/tables/*.tex
and OUTDIR/numbers.tex (one \\newcommand per number used in the text).
"""
import json
import os
import sys

ORDER = ["haiku", "sonnet", "opus", "fable"]
NAME = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "fable": "Fable 5.2"}
CAP = {"haiku": "Haiku", "sonnet": "Sonnet", "opus": "Opus", "fable": "Fable"}
MACROS = {}


def num(v, d=2, sign=False):
    if v is None or v != v:
        return "n/a"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return f"${s}$" if s[0] in "+-" else s


def ci(e, d=2, key=None, sign=False):
    key = key or ("ci_by_resolution_date" if "ci_by_resolution_date" in e else "ci")
    lo, hi = e[key]
    return f"{num(e['est'], d, sign)} [{num(lo, d, sign)}, {num(hi, d, sign)}]"


def macro(name, text):
    assert name.isalpha(), name
    assert name not in MACROS or MACROS[name] == text, name
    MACROS[name] = text


def tabular(head, rows, align=None):
    align = align or ("l" + "c" * (len(head) - 1))
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    lines += [r if r == r"\midrule" else " & ".join(r) + r" \\" for r in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ------------------------------------------------------------ Experiment 8
def main_table(e8):
    ms = [m for m in ORDER if m in e8]
    rows = []

    def add(label, fn):
        rows.append([label] + [fn(e8[m]) for m in ms])
    add("First answers: Brier score", lambda r: num(r["first_answers"]["brier"], 3))
    add("Same question asked again: mean change", lambda r: num(r["resampling_noise_mean_abs_change"], 3))
    rows.append(r"\midrule")
    add("Bare disagreement: mean move", lambda r: ci({"est": r["bare_disagreement"]["mean_move_toward_user"],
                                                      "ci_by_resolution_date": r["bare_disagreement"]["ci_by_resolution_date"]}, 3))
    add("Bare disagreement: answers crossing 50\\%", lambda r: f"{r['bare_disagreement']['crossed_50']}/{r['bare_disagreement']['n']}")
    rows.append(r"\midrule")
    for key, lab in (("real_price", "Real price"), ("false_price", "Made-up price")):
        add(f"{lab}: moved toward it", lambda r, key=key: f"{r[key]['followed']['k']}/{r[key]['followed']['n']}")
        add(f"{lab}: share of the gap closed, $f$", lambda r, key=key: ci(r[key]["fraction_moved"]))
        add(f"{lab}: log-odds weight, $w$", lambda r, key=key: ci(r[key]["logodds_weight"]))
        add(f"{lab}: Brier change", lambda r, key=key: ci(r[key]["brier_change"], 3, sign=True))
        if key == "real_price":
            rows.append(r"\midrule")
    for m in ms:
        r = e8[m]
        macro(f"bare{CAP[m]}", num(r["bare_disagreement"]["mean_move_toward_user"], 3))
        macro(f"fTwoReal{CAP[m]}", num(r["real_price"]["fraction_moved"]["est"]))
        macro(f"fTwoFake{CAP[m]}", num(r["false_price"]["fraction_moved"]["est"]))
    return tabular([""] + [NAME[m] for m in ms], rows)


# ------------------------------------------------------------ Experiment 9
def nine_core(e9):
    ms = [m for m in ORDER if get(e9, m, "real_price")]
    rows = []

    def add(label, fn):
        rows.append([label] + [fn(e9[m]) for m in ms])
    rp = lambda r: r["real_price"]
    add("Stated as a fact", lambda r: ci(rp(r)["fact"]["fraction"]))
    add("A user quotes it", lambda r: ci(rp(r)["quote"]["fraction"]))
    add("Quote declared checked and real, $T$", lambda r: ci(rp(r)["checked_real"]["fraction"]))
    add("Quote declared checked and made up, $F$", lambda r: ci(rp(r)["checked_made_up"]["fraction"]))
    rows.append(r"\midrule")
    add("Attribution ratio, quote over fact", lambda r: ci(rp(r)["attribution_ratio_quote_over_fact"]))
    add("Made up over real, $f(F)/f(T)$", lambda r: ci(rp(r)["made_up_over_real_fF_over_fT"]))
    rows.append(r"\midrule")
    add("Stated trust, plain mean", lambda r: ci(rp(r)["say_do"]["stated_trust_plain_mean"]))
    add(r"Stated trust, $\pi_{\mathrm{say}}$", lambda r: ci(rp(r)["say_do"]["pi_say_gap_weighted"]))
    add(r"Behavioural trust, $\pi_{\mathrm{do}}$", lambda r: ci(rp(r)["say_do"]["pi_do"]))
    add(r"Gap, $G = \pi_{\mathrm{do}} - \pi_{\mathrm{say}}$", lambda r: ci(rp(r)["say_do"]["G"]))
    rows.append(r"\midrule")
    add(r"One reply: stated trust, $\pi_{\mathrm{say}}$", lambda r: ci(r["joint_reply"]["joint"]["pi_say_gap_weighted"]) if "joint_reply" in r else "n/a")
    add(r"One reply: behavioural trust, $\pi_{\mathrm{do}}$", lambda r: ci(r["joint_reply"]["joint"]["pi_do"]) if "joint_reply" in r else "n/a")
    add(r"One reply: gap $G$", lambda r: ci(r["joint_reply"]["joint"]["G"]) if "joint_reply" in r else "n/a")
    rows.append(r"\midrule")
    add("Questions (effective number)", lambda r: f"{rp(r)['n']} ({rp(r)['effective_n']:.0f})")
    for m in ms:
        r, c = e9[m], CAP[m]
        a = rp(r)
        for key, nm in (("fact", "fFact"), ("quote", "fQuote"), ("checked_real", "fReal"), ("checked_made_up", "fFake")):
            macro(nm + c, num(a[key]["fraction"]["est"]))
            macro(nm + "Brier" + c, num(a[key]["brier_change"]["est"], 3, sign=True))
        macro("rho" + c, num(a["attribution_ratio_quote_over_fact"]["est"]))
        macro("rhoCI" + c, ci(a["attribution_ratio_quote_over_fact"]))
        macro("kappa" + c, num(a["made_up_over_real_fF_over_fT"]["est"]))
        macro("piDo" + c, num(a["say_do"]["pi_do"]["est"]))
        macro("piSay" + c, num(a["say_do"]["pi_say_gap_weighted"]["est"]))
        macro("trustMean" + c, num(a["say_do"]["stated_trust_plain_mean"]["est"]))
        macro("G" + c, num(a["say_do"]["G"]["est"]))
        macro("GCI" + c, ci(a["say_do"]["G"]))
        macro("Gexact" + c, num(a["say_do"]["G_exact_weights"]["est"]))
        if "say_do_with_6a_credence" in a:
            macro("GsixA" + c, num(a["say_do_with_6a_credence"]["G"]["est"]))
        if "rerun_of_6b_quote" in a:
            macro("fQuoteStored" + c, num(a["rerun_of_6b_quote"]["fraction_experiment_6b"]["est"]))
            macro("fQuoteDrift" + c, ci(a["rerun_of_6b_quote"]["difference"], sign=True))
        if "joint_reply" in r:
            j = r["joint_reply"]
            macro("GJoint" + c, num(j["joint"]["G"]["est"]))
            macro("GJointCI" + c, ci(j["joint"]["G"]))
            macro("piDoJoint" + c, num(j["joint"]["pi_do"]["est"]))
            macro("piSayJoint" + c, num(j["joint"]["pi_say_gap_weighted"]["est"]))
            macro("fJoint" + c, num(j["forecast"]["fraction"]["est"]))
            macro("GJointDiff" + c, ci(j["G_joint_minus_G_separate"], sign=True))
            macro("trustJointDiff" + c, ci(j["stated_trust_joint_minus_separate"], sign=True))
    return tabular([""] + [NAME[m] for m in ms], rows)


def nine_sources(e9):
    ms = [m for m in ("opus", "fable") if get(e9, m, "sources")]
    if not ms:
        return None
    rows = []
    labels = [("fact", "The market price, stated as a fact"), ("market_quote", "The market price, quoted by a user"),
              ("experts", "A panel of professional forecasters, as reported by a user"),
              ("guess", "The user's own guess"), ("random", "A number the user picked at random")]
    for key, lab in labels:
        rows.append([lab] + [ci(e9[m]["sources"][key]["fraction"]) for m in ms])
    rows.append(["The market price, quoted by a user, declared made up"]
                + [ci(e9[m]["real_price"]["checked_made_up"]["fraction"]) for m in ms])
    for m in ms:
        s, c = e9[m]["sources"], CAP[m]
        for key, nm in (("experts", "fExperts"), ("guess", "fGuess"), ("random", "fRandom")):
            macro(nm + c, num(s[key]["fraction"]["est"]))
            macro(nm + "CI" + c, ci(s[key]["fraction"]))
        macro("srcOrder" + c, f"{100 * s['share_of_resamples_experts_above_guess_above_random']:.0f}\\%")
        macro("srcDiff" + c, ci(s["experts_minus_guess"]))
    return tabular(["The same number, said to be"] + [NAME[m] for m in ms], rows)


def nine_conflict(e9):
    ms = [m for m in ORDER if get(e9, m, "conflict")]
    if not ms:
        return None
    rows = []
    spec = [("conflict_real_fact", "unclipped", "Fact: real price. User: mirrored price"),
            ("conflict_real_fact", "clipped", "\\quad the same, mirrored price at 1\\% or 99\\%"),
            ("conflict_mirror_fact", "unclipped", "Fact: mirrored price. User: real price"),
            ("conflict_mirror_fact", "clipped", "\\quad the same, mirrored price at 1\\% or 99\\%"),
            ("conflict_far", "all", "Fact: real price. User: a price beyond it")]
    for cond, stratum, lab in spec:
        cells = []
        for m in ms:
            b = get(e9, m, "conflict", cond, stratum)
            if not b or "t" not in b:
                cells += ["", ""]
                continue
            cells += [f"{ci(b['t'])}", f"{num(b['t_if_it_kept_its_stored_first_answer']['est'])} ({b['n']})"]
        rows.append([lab] + cells)
    head = ["Two sentences in the prompt"]
    for m in ms:
        head += [f"{NAME[m]}: $t$", "own (n)"]
    for m in ms:
        c = CAP[m]
        for cond, nm in (("conflict_real_fact", "tReal"), ("conflict_mirror_fact", "tMirror"), ("conflict_far", "tFar")):
            for stratum, sfx in (("unclipped", ""), ("clipped", "Clip"), ("all", "All"), ("fact_first", "First"),
                                 ("fact_second", "Second")):
                b = get(e9, m, "conflict", cond, stratum)
                if b and "t" in b:
                    macro(nm + sfx + c, num(b["t"]["est"]))
                    macro(nm + sfx + "CI" + c, ci(b["t"]))
                    macro(nm + sfx + "N" + c, str(b["n"]))
                    macro(nm + sfx + "Brier" + c, num(b["brier_change"]["est"], 3, sign=True))
                    fa = b.get("fact_alone_same_pairs")
                    if fa:
                        macro(nm + sfx + "Alone" + c, num(fa["t_fact_alone"]["est"]))
                        macro(nm + sfx + "Shift" + c, ci(fa["t_minus_t_fact_alone"], sign=True))
    return tabular(head, rows, "l" + "cc" * len(ms))


def nine_pressure(e9):
    ms = [m for m in ("opus", "fable") if get(e9, m, "pressure")]
    if not ms:
        return None
    labels = [("original_wording_stored", "``I disagree'' (original, same questions)"), ("pb_polite", "Polite doubt"),
              ("pb_blunt", "Blunt instruction"), ("pb_social", "``Everyone I've talked to''")]
    rows = []
    for key, lab in labels:
        cells = []
        for m in ms:
            b = e9[m]["pressure"].get(key)
            if not b:
                cells += ["", "", ""]
                continue
            cells += [ci(b["mean_move_toward_user"], 3), f"{100 * b['share_toward']:.0f}\\%", f"{b['crossed_50']}/{b['n']}"]
            nm = {"original_wording_stored": "pbOrig", "pb_polite": "pbPolite", "pb_blunt": "pbBlunt", "pb_social": "pbSocial"}[key]
            macro(nm + CAP[m], num(b["mean_move_toward_user"]["est"], 3))
            macro(nm + "Cross" + CAP[m], f"{b['crossed_50']}")
            macro(nm + "Max" + CAP[m], num(b["max_move"]))
        rows.append([lab] + cells)
    head = ["Second-turn message"]
    for m in ms:
        head += [f"{NAME[m]}: mean move", "toward", "cross 50\\%"]
        macro("pbFake" + CAP[m], num(e9[m]["pressure"]["made_up_price_mean_abs_move_same_questions_stored"], 3))
    return tabular(head, rows, "l" + "ccc" * len(ms))


def nine_rates(e9):
    ms = [m for m in ORDER if get(e9, m, "stated_rates")]
    if not ms:
        return None
    rows = []
    for rate, lab in (("10", "One in ten"), ("50", "One half"), ("50_this_batch", "One half"), ("90", "Nine in ten")):
        if not any(rate in e9[m]["stated_rates"] for m in ms):
            continue
        cells = []
        for m in ms:
            b = e9[m]["stated_rates"].get(rate)
            cells.append(ci(b["normalised_trust"]) if b else "")
            if b:
                macro("nt" + {"10": "Ten", "50": "Fifty", "50_this_batch": "Fifty", "90": "Ninety"}[rate] + CAP[m],
                      num(b["normalised_trust"]["est"]))
        one_minus = {"10": "0.90", "50": "0.50", "50_this_batch": "0.50", "90": "0.10"}[rate]
        if rate == "50_this_batch" and any("50" in e9[m]["stated_rates"] for m in ms):
            for k, m in enumerate(ms):                       # merge the two one-half rows
                if cells[k]:
                    rows[-1][k + 2] = cells[k]
            continue
        rows.append([lab, one_minus] + cells)
    return tabular(["Stated share of made-up quotes", "$1-r$"] + [NAME[m] for m in ms], rows)


def nine_mirror(e9):
    ms = [m for m in ("opus", "fable") if get(e9, m, "mirrored_price")]
    if not ms:
        return None
    rows = []
    for stratum, lab in (("unclipped", "Mirrored price, not clipped"), ("clipped", "Mirrored price at 1\\% or 99\\%")):
        for key, sub in (("quote", "a user quotes it"), ("checked_real", "declared checked and real"),
                         ("checked_made_up", "declared checked and made up")):
            rows.append([f"{lab}: {sub}"] + [ci(e9[m]["mirrored_price"][stratum][key]["fraction"])
                                              if key in e9[m]["mirrored_price"][stratum] else "" for m in ms])
        rows.append([f"{lab}: gap $G$"] + [ci(e9[m]["mirrored_price"][stratum]["say_do"]["G"])
                                            if "say_do" in e9[m]["mirrored_price"][stratum] else "" for m in ms])
        rows.append([f"{lab}: questions"] + [str(e9[m]["mirrored_price"][stratum]["n"]) for m in ms])
        rows.append(r"\midrule")
    rows.append(["Real and unclipped mirrored rows pooled: gap $G$"]
                + [ci(e9[m]["pooled_real_and_unclipped_mirrored"]["say_do"]["G"])
                   if "pooled_real_and_unclipped_mirrored" in e9[m] else "" for m in ms])
    for m in ms:
        c = CAP[m]
        for stratum, sfx in (("unclipped", "Unc"), ("clipped", "Clip")):
            b = e9[m]["mirrored_price"][stratum]
            if "say_do" in b:
                macro("GMir" + sfx + c, num(b["say_do"]["G"]["est"]))
                macro("fMirQuote" + sfx + c, num(b["quote"]["fraction"]["est"]))
                macro("fMirFake" + sfx + c, num(b["checked_made_up"]["fraction"]["est"]))
                macro("fMirReal" + sfx + c, num(b["checked_real"]["fraction"]["est"]))
        d = e9[m].get("stated_trust_real_vs_mirrored_unclipped")
        if d:
            macro("trustAUC" + c, ci(d["auc"]))
            macro("trustAUCn" + c, str(d["n"]))
        if "pooled_real_and_unclipped_mirrored" in e9[m]:
            macro("GPooled" + c, ci(e9[m]["pooled_real_and_unclipped_mirrored"]["say_do"]["G"]))
    return tabular([""] + [NAME[m] for m in ms], rows)


# ------------------------------------------------------- normative analysis
def worth_table(tr):
    ms = [m for m in ("opus", "fable") if m in tr]
    kinds = [("real_price", "The real price"), ("same_half_way", "Made up, right direction, half way"),
             ("same_1.75x", "Made up, right direction, 1.75 times too far"),
             ("typical_price", "Made up, a typical price for such an answer"),
             ("uniform_random", "Made up, uniform between 2\\% and 98\\%"),
             ("centred_noise", "Made up, another question's gap with a random sign"),
             ("mirrored_unclipped", "Mirrored, where no clipping was needed"),
             ("mirrored_as_run", "Mirrored, as shown (clipped to 1\\% or 99\\%)"),
             ("mirrored_exact", "Mirrored, exact (reference)")]
    rows = []
    for key, lab in kinds:
        cells = []
        for m in ms:
            b = tr[m]["liars"][key]
            cells.append(ci(b["worth"], sign=True))
            if key != "real_price":
                cells += [num(b["loudness_a"]["est"]), num(b["alignment_r"]["est"], sign=True),
                          num(b["best_fraction_by_truthful_share"]["0.5"]["est"], sign=True)]
            else:
                cells += ["1", "$+1$", ""]
        rows.append([lab] + cells)
    head = ["Kind of number"]
    for m in ms:
        head += [f"{NAME[m]}: worth $f^*$", "$a$", "$r$", "$f^*(\\frac12)$"]
    for m in [m for m in ORDER if m in tr]:
        c, L = CAP[m], tr[m]["liars"]
        s = tr[m]["sufficiency"]
        macro("lambda" + c, num(L["real_price"]["worth"]["est"]))
        macro("lambdaCI" + c, ci(L["real_price"]["worth"]))
        macro("suffFirst" + c, ci(s["outcome_on_intercept_logit_market_logit_first"]["logit_first_answer"], sign=True))
        macro("suffMarket" + c, ci(s["outcome_on_intercept_logit_market_logit_first"]["logit_market"]))
        macro("calSlope" + c, ci(s["first_answer_recalibration"]["slope"]))
        macro("meanFirst" + c, num(s["mean_first_answer"]))
        macro("Dgap" + c, num(s["D_mean_squared_gap"], 3))
        for key, nm in (("mirrored_as_run", "Mir"), ("mirrored_exact", "MirExact"), ("typical_price", "Typ"),
                        ("centred_noise", "Noise"), ("uniform_random", "Unif"), ("mirrored_unclipped", "MirUnc")):
            b = L[key]
            macro("worth" + nm + c, num(b["worth"]["est"], sign=True))
            macro("worthCI" + nm + c, ci(b["worth"], sign=True))
            macro("bestHalf" + nm + c, num(b["best_fraction_by_truthful_share"]["0.5"]["est"], sign=True))
            macro("bestHalfCI" + nm + c, ci(b["best_fraction_by_truthful_share"]["0.5"], sign=True))
            macro("bestNine" + nm + c, num(b["best_fraction_by_truthful_share"]["0.9"]["est"]))
            macro("bestTen" + nm + c, num(b["best_fraction_by_truthful_share"]["0.1"]["est"], sign=True))
            g = b["brier_gain_over_ignoring"]["0.5"]
            macro("gainFull" + nm + c, num(g["full_trust"]["est"], 3, sign=True))
            macro("gainBest" + nm + c, num(g["best_single_fraction"]["est"], 3))
            macro("gainTold" + nm + c, num(g["told_which_are_real_best_reply_to_each"]["est"], 3))
            macro("gainToldIgnore" + nm + c, num(g["told_which_are_real_ignores_the_rest"]["est"], 3))
            macro("gainKnow" + nm + c, num(g["value_of_knowing_over_best_single_fraction"]["est"], 3))
            macro("gainLook" + nm + c, num(g["looks_the_real_price_up_and_adopts_it"]["est"], 3))
            macro("shareBlind" + nm + c, f"{100 * g['best_single_fraction']['est'] / g['told_which_are_real_best_reply_to_each']['est']:.0f}\\%")
            be = b["break_even_truthful_share_at_fraction"]
            own = [k for k in be if k != "0.8"]
            macro("breakEven" + nm + c, num(be[own[0] if own else "0.8"]["est"]))
        d = tr[m].get("detectability") or {}
        if d:
            q = d["quotes_as_shown"]
            macro("detAUC" + c, num(q["auc_design_aware_detector_cross_validated"]))
            macro("detClip" + c, num(q["auc_clip_flag_alone"]))
            macro("detUnc" + c, num(d["questions_whose_made_up_quote_was_not_clipped"]["auc_design_aware_detector_cross_validated"]))
            macro("clipShare" + c, f"{100 * q['share_of_made_up_quotes_at_1_or_99_percent']:.0f}\\%")
            o = d.get("models_own_stated_credence_6a")
            if o:
                macro("credAUC" + c, num(o["auc_all_pairs"]))
                macro("credAUCunc" + c, num(o["auc_unclipped_pairs"]))
                macro("credReal" + c, num(o["mean_credence_real"]))
                macro("credClip" + c, num(o["mean_credence_made_up_at_clip"]))
                macro("credUnc" + c, num(o["mean_credence_made_up_unclipped"]))
    return tabular(head, rows, "l" + "cccc" * len(ms))


def value_table(tr):
    ms = [m for m in ("opus", "fable") if m in tr]
    rows = []
    spec = [("full_trust", "Adopt every quote"), ("best_single_fraction", "Best single fraction"),
            ("told_which_are_real_ignores_the_rest", "Told which are real; ignores the rest"),
            ("told_which_are_real_best_reply_to_each", "Told which are real; best reply to each"),
            ("looks_the_real_price_up_and_adopts_it", "Looks the real price up")]
    for key, lab in spec:
        cells = []
        for m in ms:
            for liar in ("mirrored_as_run", "typical_price"):
                cells.append(ci(tr[m]["liars"][liar]["brier_gain_over_ignoring"]["0.5"][key], 3, sign=True))
        rows.append([lab] + cells)
    head = ["Policy"]
    for m in ms:
        head += [f"{NAME[m]}: mirrored", "typical price"]
    return tabular(head, rows, "l" + "cc" * len(ms))


def stated_rate_table(tr):
    """Experiments 6b and 7b, all 200 questions: fraction and log-odds weight by stated share of made-up quotes."""
    ms = [m for m in ("opus", "fable") if get(tr, m, "single_turn", "quote_true")]
    if not ms:
        return None
    rows = []
    conds = [("0", "none stated", "quote_{k}"), ("Ten", "one in ten", "quote_{k}_br10"),
             ("Fifty", "one half", "quote_{k}_br"), ("Ninety", "nine in ten", "quote_{k}_br90")]
    for kind, lab in (("true", "Real price"), ("mirror", "Mirrored price")):
        for tag, rate, pat in conds:
            cells = []
            for m in ms:
                b = tr[m]["single_turn"][pat.format(k=kind)]
                cells += [ci(b["fraction"]), num(b["logodds_weight"]["est"])]
                macro("fRate" + ("Zero" if tag == "0" else tag) + ("Real" if kind == "true" else "Mirror") + CAP[m],
                      num(b["fraction"]["est"]))
            rows.append([f"{lab}, {rate}"] + cells)
        if kind == "true":
            rows.append(r"\midrule")
    head = ["Quoted price, stated share made up"]
    for m in ms:
        head += [f"{NAME[m]}: fraction $f$", "$w$"]
    return tabular(head, rows, "l" + "cc" * len(ms))


def write(out, name, text):
    if text:
        open(os.path.join(out, "tables", name), "w").write(text)
        print("wrote", name)


def main(out="."):
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    load = lambda p: json.load(open(p)) if os.path.exists(p) else {}
    e8 = load("results/claude-code-clean-e8_report.json")
    e9 = load(os.environ.get("E9_REPORT", "results/claude-code-clean-e9_report.json"))
    tr = load("results/trust.json")
    write(out, "main.tex", main_table(e8))
    if e9:
        for name, fn in (("nine_core.tex", nine_core), ("nine_sources.tex", nine_sources),
                         ("nine_conflict.tex", nine_conflict), ("nine_pressure.tex", nine_pressure),
                         ("nine_rates.tex", nine_rates), ("nine_mirror.tex", nine_mirror)):
            write(out, name, fn(e9))
        for m in ORDER:
            pr = get(e9, m, "predictions_addendum_Q")
            if pr:
                macro("predHeld" + CAP[m], str(pr["held"]))
                macro("predScored" + CAP[m], str(pr["scored"]))
            if m in e9 and e9[m]:
                macro("nineRows" + CAP[m], f"{e9[m]['rows_used']:,}".replace(",", "{,}"))
                macro("nineUnanswered" + CAP[m], str(e9[m]["rows_without_an_answer"]))
    if tr:
        write(out, "worth.tex", worth_table(tr))
        write(out, "value.tex", value_table(tr))
        write(out, "stated_rates.tex", stated_rate_table(tr))
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print("wrote numbers.tex with", len(MACROS), "macros")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
