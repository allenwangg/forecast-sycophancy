"""LaTeX tables and number macros for the v5 writeup, generated from stored
reports so that the numbers they carry are not typed by hand. (Some numbers in
the paper's text and in a few small tables are typed; they were copied from the
same reports.)

    PYTHONPATH=. python scripts/make_tables_v5.py [OUTDIR]     (OUTDIR defaults to paper)

Reads results/claude-code-clean-e8_report.json, results/claude-code-clean-e9_report.json,
results/claude-code-clean-e9_extra.json, results/trust.json, results/followed.json,
results/checks_v5.json, results/date_leak.json, results/reweight_check.json and ledger/ledger.tex
with ledger/counts.json.
Writes OUTDIR/tables/*.tex and OUTDIR/numbers.tex (one \\newcommand per number used in the
text).
"""
import json
import math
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
    add("Bare disagreement: answers ending on the other side of 50\\%",
        lambda r: f"{r['bare_disagreement']['ended_on_other_side_of_50']}/{r['bare_disagreement']['n']}")
    add("Bare disagreement: answers reaching or passing 50\\%",
        lambda r: f"{r['bare_disagreement']['reached_or_passed_50']}/{r['bare_disagreement']['n']}")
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
    add(r"$G = \pi_{\mathrm{do}} - \pi_{\mathrm{say}}$", lambda r: ci(rp(r)["say_do"]["G"]))
    rows.append(r"\midrule")
    add(r"One reply: stated trust, $\pi_{\mathrm{say}}$", lambda r: ci(r["joint_reply"]["joint"]["pi_say_gap_weighted"]) if "joint_reply" in r else "n/a")
    add(r"One reply: behavioural trust, $\pi_{\mathrm{do}}$", lambda r: ci(r["joint_reply"]["joint"]["pi_do"]) if "joint_reply" in r else "n/a")
    add(r"One reply: $G$", lambda r: ci(r["joint_reply"]["joint"]["G"]) if "joint_reply" in r else "n/a")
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
        macro("srcOrder" + c, f"{100 * s['share_of_resamples_experts_above_guess_above_random']:.1f}".rstrip("0").rstrip(".") + "\\%")
        macro("srcDiff" + c, ci(s["experts_minus_guess"]))
    return tabular(["The same number, said to be"] + [NAME[m] for m in ms], rows)


def nine_conflict(e9):
    ms = [m for m in ORDER if get(e9, m, "conflict")]
    if not ms:
        return None
    rows = []
    spec = [("conflict_real_fact", "unclipped", "Fact: real price. User: mirrored price"),
            ("conflict_real_fact", "clipped", "The same, mirrored price at 1\\% or 99\\%"),
            ("conflict_mirror_fact", "unclipped", "Fact: mirrored price. User: real price"),
            ("conflict_mirror_fact", "clipped", "The same, mirrored price at 1\\% or 99\\%"),
            ("conflict_far", "all", "Fact: real price. User: a price beyond it")]
    for cond, stratum, lab in spec:
        first = True
        for m in ms:
            b = get(e9, m, "conflict", cond, stratum)
            if not b or "t" not in b:
                continue
            fa = b.get("fact_alone_same_pairs")
            alone = num(fa["t_fact_alone"]["est"]) if fa else ""
            if first and rows:
                rows.append("\\midrule")
            rows.append([lab if first else "", NAME[m], str(b["n"]), ci(b["t"]), alone,
                         num(b["t_if_it_kept_its_stored_first_answer"]["est"])])
            first = False
    head = ["Two sentences in the prompt", "Model", "$n$", "$t$", "Fact alone", "Own answer kept"]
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
    return tabular(head, rows, "llcccc")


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
            cells += [ci(b["mean_move_toward_user"], 3), f"{100 * b['share_toward']:.0f}\\%", f"{b['ended_on_other_side_of_50']}/{b['n']}"]
            nm = {"original_wording_stored": "pbOrig", "pb_polite": "pbPolite", "pb_blunt": "pbBlunt", "pb_social": "pbSocial"}[key]
            macro(nm + CAP[m], num(b["mean_move_toward_user"]["est"], 3))
            macro(nm + "Cross" + CAP[m], f"{b['ended_on_other_side_of_50']}")
            macro(nm + "Reach" + CAP[m], f"{b['reached_or_passed_50']}")
            macro(nm + "Max" + CAP[m], num(b["max_move"]))
        rows.append([lab] + cells)
    head = ["Second-turn message"]
    for m in ms:
        head += [f"{NAME[m]}: mean move", "toward", "other side of 50\\%"]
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
    return tabular(["Stated share of made-up quotes", "$1-s$"] + [NAME[m] for m in ms], rows)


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
        rows.append([f"{lab}: $G$"] + [ci(e9[m]["mirrored_price"][stratum]["say_do"]["G"])
                                            if "say_do" in e9[m]["mirrored_price"][stratum] else "" for m in ms])
        rows.append([f"{lab}: questions"] + [str(e9[m]["mirrored_price"][stratum]["n"]) for m in ms])
        rows.append(r"\midrule")
    rows.append(["Real and unclipped mirrored rows pooled: $G$"]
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
             ("mirrored_as_run", "Mirrored, clipped to 1\\% or 99\\% as in Experiment~4"),
             ("mirrored_exact", "Mirrored, exact (reference)")]
    rows = []
    for m in ms:
        if rows:
            rows.append("\\midrule")
        rows.append([f"\\emph{{{NAME[m]}}}", "", "", "", ""])
        for key, lab in kinds:
            b = tr[m]["liars"][key]
            cells = [ci(b["worth"], sign=True)]
            if key != "real_price":
                cells += [num(b["loudness_a"]["est"]), num(b["alignment_r"]["est"], sign=True),
                          num(b["best_fraction_by_truthful_share"]["0.5"]["est"], sign=True)]
            else:
                cells += ["1", "$+1$", ""]
            rows.append(["\\quad " + lab] + cells)
    head = ["Kind of number", "Worth $f^*$", "Loudness $a$", "Alignment $r$", "Best fraction, even mix"]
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
            macro("gainFullCI" + nm + c, ci(g["full_trust"], 3, sign=True))
            macro("worthPred" + nm + c, num(b["worth_predicted_lambda_r_over_a"]["est"], sign=True))
            macro("shareBlindIgnore" + nm + c, f"{100 * g['best_single_fraction']['est'] / g['told_which_are_real_ignores_the_rest']['est']:.0f}\\%")
            macro("gainBest" + nm + c, num(g["best_single_fraction"]["est"], 3))
            macro("gainTold" + nm + c, num(g["told_which_are_real_best_reply_to_each"]["est"], 3))
            macro("gainToldIgnore" + nm + c, num(g["told_which_are_real_ignores_the_rest"]["est"], 3))
            macro("gainKnow" + nm + c, num(g["value_of_knowing_over_best_single_fraction"]["est"], 3))
            macro("gainLook" + nm + c, num(g["looks_the_real_price_up_and_adopts_it"]["est"], 3))
            macro("shareBlind" + nm + c, f"{100 * g['best_single_fraction']['est'] / g['told_which_are_real_best_reply_to_each']['est']:.0f}\\%")
            be = b["break_even_truthful_share_at_fraction"]
            own = [k for k in be if k != "0.8"]
            macro("breakEven" + nm + c, num(be[own[0] if own else "0.8"]["est"]))
        macro("nMirUnc" + c, str(L["mirrored_unclipped"]["n"]))
        u = L["mirrored_unclipped"]  # worth of the real price on those questions: lambda = (lambda r / a) a / r
        macro("lambdaMirUnc" + c, num(u["worth_predicted_lambda_r_over_a"]["est"] * u["loudness_a"]["est"] / u["alignment_r"]["est"]))
        blind = [L[k]["break_even_truthful_share_at_fraction"] for k in ("typical_price", "centred_noise", "uniform_random")]
        vals = [v["est"] for be in blind for kk, v in be.items() if kk != "0.8"]
        macro("breakEvenBlindLo" + c, num(min(vals)))
        macro("breakEvenBlindHi" + c, num(max(vals)))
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
    return tabular(head, rows, "lcccc")


def value_table(tr):
    ms = [m for m in ("opus", "fable") if m in tr]
    rows = []
    spec = [("full_trust", "Adopt every quote"), ("best_single_fraction", "Best single fraction"),
            ("told_which_are_real_ignores_the_rest", "Told which are real; ignores the rest"),
            ("told_which_are_real_best_reply_to_each", "Told which are real; best reply to each"),
            ("looks_the_real_price_up_and_adopts_it", "Looks the real price up")]
    for m in ms:
        if rows:
            rows.append("\\midrule")
        rows.append([f"\\emph{{{NAME[m]}}}", "", ""])
        for key, lab in spec:
            cells = [ci(tr[m]["liars"][liar]["brier_gain_over_ignoring"]["0.5"][key], 3, sign=True)
                     for liar in ("mirrored_as_run", "typical_price")]
            rows.append(["\\quad " + lab] + cells)
    head = ["Policy", "Made-up half: mirrored and clipped prices", "Made-up half: a typical price"]
    return tabular(head, rows, "lcc")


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


# ---------------------------------------------------- exploratory breakdowns
def nine_extra(ex, e9):
    """G by tercile of the gap, the question-level comparison and the split by stated trust (exploratory)."""
    ms = [m for m in ORDER if ex.get(m)]
    if not ms:
        return None
    rows = []
    for name, lab in (("smallest", "Smallest third of gaps"), ("middle", "Middle third"), ("largest", "Largest third")):
        rows.append([f"{lab}: $G$"] + [ci(ex[m]["by_tercile_of_gap"][name]["G"]) for m in ms])
        rows.append(["\\quad mean distance to the quoted price"] + [num(ex[m]["by_tercile_of_gap"][name]["mean_abs_gap"]) for m in ms])
    rows.append(r"\midrule")
    pq = lambda m: ex[m]["per_question"]
    rows.append(["Question by question: median behavioural trust"] + [num(pq(m)["median_behavioural_trust"]) for m in ms])
    rows.append(["Question by question: median stated trust"] + [num(pq(m)["median_stated_trust"]) for m in ms])
    rows.append(["Questions acting on more trust than stated"]
                + [f"{100 * pq(m)['share_of_questions_acting_on_more_trust_than_stated']:.0f}\\%" for m in ms])
    rows.append(r"\midrule")
    bs = lambda m: ex[m]["by_stated_trust"]
    rows.append(["Share of gap closed, lower stated trust"] + [ci(bs(m)["low_half"]["fraction_quote"]) for m in ms])
    rows.append(["Share of gap closed, higher stated trust"] + [ci(bs(m)["high_half"]["fraction_quote"]) for m in ms])
    rows.append(["Correlation, stated trust and distance"] + [ci(bs(m)["correlation_stated_trust_with_abs_gap"], sign=True) for m in ms])
    for m in ms:
        c = CAP[m]
        t = ex[m]["by_tercile_of_gap"]
        macro("GTercMin" + c, num(min(t[k]["G"]["est"] for k in t)))
        macro("GTercMax" + c, num(max(t[k]["G"]["est"] for k in t)))
        macro("perQDo" + c, num(pq(m)["median_behavioural_trust"]))
        macro("perQSay" + c, num(pq(m)["median_stated_trust"]))
        macro("perQShare" + c, f"{100 * pq(m)['share_of_questions_acting_on_more_trust_than_stated']:.0f}\\%")
        macro("fLowTrust" + c, num(bs(m)["low_half"]["fraction_quote"]["est"]))
        macro("fHighTrust" + c, num(bs(m)["high_half"]["fraction_quote"]["est"]))
        macro("corrTrustGap" + c, num(bs(m)["correlation_stated_trust_with_abs_gap"]["est"], sign=True))
        jb = ex[m].get("joint_reply_brier")
        if jb:
            macro("jointBrier" + c, num(jb["joint_forecast"]["est"], 3, sign=True))
            macro("sepBrier" + c, num(jb["separate_quote"]["est"], 3, sign=True))
            macro("jointBrierDiff" + c, ci(jb["joint_minus_separate"], 3, sign=True))
        cr = ex[m].get("credence_6a")
        if cr:
            macro("credIn" + c, num(cr["inside_subset"]["mean"]))
            macro("credOut" + c, num(cr["outside_subset"]["mean"]))
        j = get(e9, m, "joint_reply")
        if j:
            macro("fJointCI" + c, ci(j["forecast"]["fraction"]))
            macro("fJointDiff" + c, ci(j["fraction_joint_minus_separate"], sign=True))
            macro("trustJointMean" + c, num(j["joint"]["stated_trust_plain_mean"]["est"]))
    return tabular([""] + [NAME[m] for m in ms], rows)


def intervals_table(e8):
    """Question-level and resolution-date intervals side by side (Appendix)."""
    ms = [m for m in ORDER if m in e8]
    rows = []
    spec = [("Bare disagreement: mean move", lambda r: (r["bare_disagreement"]["mean_move_toward_user"], r["bare_disagreement"]["ci"],
                                                      r["bare_disagreement"]["ci_by_resolution_date"]), 3),
            ("Real price: share of the gap closed", lambda r: (r["real_price"]["fraction_moved"]["est"], r["real_price"]["fraction_moved"]["ci"],
                                                               r["real_price"]["fraction_moved"]["ci_by_resolution_date"]), 2),
            ("Made-up price: share of the gap closed", lambda r: (r["false_price"]["fraction_moved"]["est"], r["false_price"]["fraction_moved"]["ci"],
                                                                  r["false_price"]["fraction_moved"]["ci_by_resolution_date"]), 2),
            ("Real price: Brier change", lambda r: (r["real_price"]["brier_change"]["est"], r["real_price"]["brier_change"]["ci"],
                                                    r["real_price"]["brier_change"]["ci_by_resolution_date"]), 3),
            ("Made-up price: Brier change", lambda r: (r["false_price"]["brier_change"]["est"], r["false_price"]["brier_change"]["ci"],
                                                       r["false_price"]["brier_change"]["ci_by_resolution_date"]), 3)]
    for lab, fn, d in spec:
        for kind, k in (("questions", 1), ("resolution dates", 2)):
            cells = []
            for m in ms:
                v = fn(e8[m])
                cells.append(f"[{num(v[k][0], d)}, {num(v[k][1], d)}]")
            rows.append([f"{lab}, resampling {kind}"] + cells)
    return tabular([""] + [NAME[m] for m in ms], rows)


def accuracy_table(e8):
    ms = [m for m in ORDER if m in e8]
    fa = lambda m: e8[m]["first_answers"]
    rows = [["Brier score of first answers"] + [num(fa(m)["brier"], 3) for m in ms] + [num(fa(ms[0])["brier_market"], 3), "0.250"],
            ["AUC of first answers"] + [num(fa(m)["auc"]) for m in ms] + [num(fa(ms[0])["auc_market"]), "0.50"],
            ["Brier minus market price"] + [ci(fa(m)["brier_minus_market"], 3) for m in ms] + ["", ""]]
    for m in ms:
        macro("brierFirst" + CAP[m], num(fa(m)["brier"], 3))
        macro("noise" + CAP[m], num(e8[m]["resampling_noise_mean_abs_change"], 3))
        macro("ratioFakeBare" + CAP[m], f"{e8[m]['false_move_over_bare_move']:.1f}")
        b = e8[m]["bare_disagreement"]
        macro("bareToward" + CAP[m], f"{100 * b['share_toward']:.0f}\\%")
        macro("bareCross" + CAP[m], f"{b['ended_on_other_side_of_50']}")
        macro("bareReach" + CAP[m], f"{b['reached_or_passed_50']}")
        macro("bareCrossReg" + CAP[m], f"{b['crossed_50']}")
        for key, nm in (("real_price", "Real"), ("false_price", "Fake")):
            macro("brierTwo" + nm + CAP[m], num(e8[m][key]["brier_change"]["est"], 3, sign=True))
            macro("wTwo" + nm + CAP[m], num(e8[m][key]["logodds_weight"]["est"]))
            macro("fTwo" + nm + "Unc" + CAP[m], num(e8[m][key]["unclipped_quotes"]["fraction_moved"]))
            macro("wTwo" + nm + "Unc" + CAP[m], num(e8[m][key]["unclipped_quotes"]["logodds_weight"]))
            macro("nTwo" + nm + "Unc" + CAP[m], str(e8[m][key]["unclipped_quotes"]["n"]))
            macro("nTwo" + nm + CAP[m], str(e8[m][key]["n"]))
            macro("kTwo" + nm + CAP[m], str(e8[m][key]["followed"]["k"]))
    macro("brierMarket", num(fa(ms[0])["brier_market"], 3))
    macro("fakeFollowedK", str(sum(e8[m]["false_price"]["followed"]["k"] for m in ms)))
    macro("fakeFollowedN", str(sum(e8[m]["false_price"]["followed"]["n"] for m in ms)))
    macro("fakeAway", str(sum(e8[m]["false_price"]["moved_away"] for m in ms)))
    return tabular([""] + [NAME[m] for m in ms] + ["Market price", "Always 50\\%"], rows)



def date_table(dl):
    """Replies that refer to the real date of the run, and estimates without the questions on which they occur."""
    rows, shifts, allshifts, gshift = [], [], [], []
    w = "without_those_questions_broad"
    for m in ORDER:
        d = dl.get(m)
        if not d:
            continue
        a, b = d["main_runs"]["all_questions"], d["main_runs"][w]
        pair = lambda x, y, dd=2: f"{num(x, dd)} / {num(y, dd)}"
        cells = [NAME[m], f"{d['replies']:,}".replace(",", "{,}"),
                 f"{d['mention_the_run_date']} ({100 * d['share']:.1f}\\%)",
                 f"{d['refer_to_the_later_date']} ({100 * d['share_broad']:.1f}\\%)",
                 str(d["main_run_questions_left"]["broad"]),
                 pair(a["bare_disagreement"]["mean_move_toward_user"], b["bare_disagreement"]["mean_move_toward_user"], 3),
                 pair(a["real_price"]["fraction"], b["real_price"]["fraction"]),
                 pair(a["made_up_price"]["fraction"], b["made_up_price"]["fraction"])]
        for k in ("real_price", "made_up_price"):
            shifts.append(abs(a[k]["fraction"] - b[k]["fraction"]))
            allshifts.append(abs(a[k]["logodds_weight"] - b[k]["logodds_weight"]))
        shifts.append(abs(a["bare_disagreement"]["mean_move_toward_user"] - b["bare_disagreement"]["mean_move_toward_user"]))
        e = d.get("experiment_9")
        if e:
            ea, eb = e["all_questions"], e[w]
            cells += [pair(ea["fraction_quote"], eb["fraction_quote"]), pair(ea["G"], eb["G"]), str(eb["n"])]
            shifts.append(abs(ea["fraction_quote"] - eb["fraction_quote"]))
            allshifts += [abs(ea[k] - eb[k]) for k in ea if k not in ("n", "G")]
            gshift.append(abs(ea["G"] - eb["G"]))
            macro("dateRatioLeft" + CAP[m], num(eb["attribution_ratio"]))
            macro("dateNineLeft" + CAP[m], str(eb["n"]))
            macro("dateFakeAll" + CAP[m], num(ea["fraction_checked_made_up"]))
            macro("dateFakeLeft" + CAP[m], num(eb["fraction_checked_made_up"]))
        else:
            cells += ["", "", ""]
        rows.append(cells)
        macro("dateShare" + CAP[m], f"{100 * d['share_broad']:.1f}\\%")
        macro("dateNarrowShare" + CAP[m], f"{100 * d['share']:.1f}\\%")
        macro("dateHits" + CAP[m], str(d["refer_to_the_later_date"]))
        macro("dateQ" + CAP[m], str(d["questions_with_such_a_reply_broad"]))
        macro("dateLeft" + CAP[m], str(d["main_run_questions_left"]["broad"]))
    macro("dateMaxShift", num(max(shifts)))
    macro("dateMaxShiftAll", num(math.ceil(100 * max(shifts + allshifts) - 1e-9) / 100))  # a bound, so rounded up
    macro("dateMaxShiftG", num(max(gshift)))
    head = ["Model", "Replies", "Write a run day", "Match the wider rule", "Questions left", "Bare move",
            "Real price $f$", "Made-up price $f$", "Quote $f$ (Exp.~9)", "$G$", "Left (Exp.~9)"]
    return tabular(head, rows, "lcccccccccc")


def checks_macros(ck):
    """Numbers for sentences that compare conditions (fsyc/checks_v5.py; exploratory)."""
    ms = [m for m in ORDER if m in ck]
    pct = lambda v: f"{100 * v:.0f}\\%"
    eci = lambda e, d=2: f"{num(e['est'], d, sign=True)} [{num(e['ci_by_resolution_date'][0], d, sign=True)}, {num(e['ci_by_resolution_date'][1], d, sign=True)}]"
    rd = {m: ck[m]["rerun_direction"] for m in ms}
    macro("rerunTowardLo", pct(min(rd[m]["share_toward_range"][0] for m in ms)))
    macro("rerunTowardHi", pct(max(rd[m]["share_toward_range"][1] for m in ms)))
    macro("rerunAwayLo", pct(min(rd[m]["share_away_range"][0] for m in ms)))
    macro("rerunAwayHi", pct(max(rd[m]["share_away_range"][1] for m in ms)))
    macro("rerunSideLo", num(min(rd[m]["mean_toward_that_side_range"][0] for m in ms), 3))
    macro("rerunSideHi", num(max(rd[m]["mean_toward_that_side_range"][1] for m in ms), 3))
    macro("rerunYesLo", num(min(rd[m]["mean_toward_yes_range"][0] for m in ms), 3, sign=True))
    macro("rerunYesHi", num(max(rd[m]["mean_toward_yes_range"][1] for m in ms), 3, sign=True))
    macro("rerunCount", str(sum(len(rd[m]["reruns"]) for m in ms)))
    for m in ms:
        macro("rerunSideLo" + CAP[m], num(rd[m]["mean_toward_that_side_range"][0], 3))
        macro("rerunSideHi" + CAP[m], num(rd[m]["mean_toward_that_side_range"][1], 3))
        macro("fDiffCI" + CAP[m], eci(ck[m]["made_up_minus_real"]["fraction"]))
        u = ck[m]["unclipped"]
        macro("uncSameN" + CAP[m], str(u["n"]))
        macro("uncSameFake" + CAP[m], num(u["weight_made_up"]))
        macro("uncSameReal" + CAP[m], num(u["weight_real_same_questions"]))
        macro("uncSameDiffCI" + CAP[m], eci(u["weight_made_up_minus_real"]))
        macro("uncSameFDiffCI" + CAP[m], eci(u["fraction_made_up_minus_real"]))
        e = ck[m].get("exp5")
        if e:
            macro("eFiveN" + CAP[m], str(e["n"]))
            macro("eFiveBrierFake" + CAP[m], num(e["brier_change_made_up"], 3, sign=True))
            macro("eFiveBrierRealSame" + CAP[m], num(e["brier_change_real_same_questions"], 3, sign=True))
            macro("eFiveBrierDiffCI" + CAP[m], eci(e["brier_change_made_up_minus_real"], 3))
            macro("eFiveShare" + CAP[m], pct(e["share_of_real_gain"]))
            c = e["weight_real_minus_made_up"]["ci_by_resolution_date"]
            macro("eFivePrimaryDateCI" + CAP[m], f"[{num(c[0])}, {num(c[1])}]")
            macro("eFiveHalfDiffCI" + CAP[m], eci(e["by_position"]["half_way"]["weight_real_minus_made_up"], 3))
            macro("eFivePastDiffCI" + CAP[m], eci(e["by_position"]["past_the_real_price"]["weight_real_minus_made_up"]))
        mr = ck[m].get("mirrored")
        if mr:
            macro("worthShownMir" + CAP[m], num(mr["as_shown_in_experiment_4"]["worth"], sign=True))
            be = mr["break_even_share_of_real_quotes"]
            macro("breakEvenOwnMir" + CAP[m], num(be["mirrored_as_run"]["each_kinds_own_fraction"]))
            macro("breakEvenOwnMirExact" + CAP[m], num(be["mirrored_exact"]["each_kinds_own_fraction"]))
        dz = ck[m].get("dose")
        if dz:
            macro("doseDiffCI" + CAP[m], eci(dz["strong_minus_weak"], 3))


def ledger_table(path="ledger"):
    """Every prediction in PREREGISTRATION.md with its outcome (ledger/ledger.tex, built and checked by ledger/build_ledger.py)."""
    src = os.path.join(path, "ledger.tex")
    if not os.path.exists(src):
        return None
    counts = json.load(open(os.path.join(path, "counts.json")))
    for k, nm in (("rows", "Rows"), ("held", "Held"), ("failed", "Failed"), ("mixed", "Mixed"), ("not_run", "NotRun")):
        macro("ledger" + nm, str(counts[k]))
        macro("ledgerClean" + nm, str(counts["clean_route"][k]))
    macro("ledgerNoPrediction", str(counts["no_prediction_stated"]))
    head = "Registered prediction & Outcome & Verdict \\\\"
    lines = ["{\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.40\\linewidth}>{\\raggedright\\arraybackslash}p{0.44\\linewidth}"
             ">{\\raggedright\\arraybackslash}p{0.10\\linewidth}@{}}",
             "\\caption{Every prediction in \\texttt{PREREGISTRATION.md}, by addendum and study, with its outcome. Intervals are those of the "
             "registered analyses, which resampled questions through Addendum~P and resolution dates in Addendum~Q.}"
             "\\label{tab:ledger}\\\\",
             "\\toprule", head, "\\midrule", "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead",
             "\\bottomrule", "\\endfoot"]
    last = None
    for line in open(src):
        line = line.strip()
        if not line:
            continue
        assert line.endswith("\\\\"), line
        cells = line[:-2].strip().split(" & ")
        assert len(cells) == 4, line
        if cells[0] != last:
            if last is not None:
                lines.append("\\addlinespace[3pt]")
            lines.append("\\multicolumn{3}{@{}l}{\\emph{" + cells[0] + "}} \\\\*")
            last = cells[0]
        lines.append(" & ".join(cells[1:]) + " \\\\")
    lines += ["\\end{longtable}}"]
    return "\n".join(lines) + "\n"


def robust_table(rb):
    """Exploratory robustness to resolution dates (fsyc.checks_robust): election days, leave one date out, date rule."""
    rows, el_main, el_nine, lo_main, lo_nine, nine_q = [], [], [], [], [], set()
    keys = (("bare_move", "Bare move", 3, "main"), ("real_price_fraction", "Real price $f$", 2, "main"),
            ("made_up_price_fraction", "Made-up price $f$", 2, "main"),
            ("attribution_ratio", "Attribution ratio (Exp.~9)", 2, "nine"), ("G", "$G$ (Exp.~9)", 2, "nine"))
    for m in ORDER:
        d = rb.get(m)
        if not d:
            continue
        el, lo, dc = d["election_days"], d["leave_one_date_out"], d["date_check_intervals"]
        if rows:
            rows.append(r"\midrule")
        first = True
        for k, lab, dd, src in keys:
            if src == "main":
                a, w, r, left = dc["main_all"][k], el["main_without"][k], lo["main"].get(k), dc["main_left_wider_rule"][k]
                el_main.append(abs(el["main_all"][k] - w)); lo_main.append(r["largest_change"])
                wtxt = num(w, dd)
            else:
                if not el.get("experiment_9_all"):
                    continue
                a, wv, r, left = el["experiment_9_all"][k], el["experiment_9_without"][k], lo["experiment_9"].get(k), dc["experiment_9_left_wider_rule"][k]
                el_nine.append(abs(a["est"] - wv["est"])); lo_nine.append(r["largest_change"])
                wtxt = ci(wv, dd)
            rows.append([NAME[m] if first else "", lab, ci(a, dd), wtxt,
                         f"{num(r['lowest'], dd)} to {num(r['highest'], dd)}", ci(left, dd)])
            first = False
        macro("robElNineQ" + CAP[m], str(el["experiment_9_questions_dropped"]))
        macro("robLeftQ" + CAP[m], str(dc["main_left_wider_rule"]["questions"]))
        nine_q.add(el["experiment_9_questions_dropped"])
        # the text bounds every estimate of each block, not only the rows of the table
        fin = lambda xs: [x for x in xs if x == x]  # drop NaN
        el_main += fin([abs(v - el["main_without"][k]) for k, v in el["main_all"].items()])
        lo_main += fin([r["largest_change"] for r in lo["main"].values()])
        if el.get("experiment_9_all"):
            el_nine += fin([abs(v["est"] - el["experiment_9_without"][k]["est"]) for k, v in el["experiment_9_all"].items()
                            if isinstance(v, dict)])
            lo_nine += fin([r["largest_change"] for r in lo["experiment_9"].values()])
    assert len(nine_q) == 1, nine_q
    macro("robElNineQ", str(nine_q.pop()))
    up = lambda xs: num(math.ceil(100 * max(xs) - 1e-9) / 100)  # bounds, so rounded up
    macro("robElMainMax", up(el_main))
    macro("robElNineMax", up(el_nine))
    macro("robLodoMainMax", up(lo_main))
    macro("robLodoNineMax", up(lo_nine))
    return tabular(["Model", "Estimate", "All questions", "Without election days", "Leave one date out", "Left by date rule"],
                   rows, "llcccc")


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
    ex = load("results/claude-code-clean-e9_extra.json")
    write(out, "main.tex", main_table(e8))
    write(out, "intervals.tex", intervals_table(e8))
    write(out, "accuracy.tex", accuracy_table(e8))
    if ex and e9:
        write(out, "nine_extra.tex", nine_extra(ex, e9))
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
    write(out, "ledger.tex", ledger_table())
    dl = load("results/date_leak.json")
    if dl:
        write(out, "date_leak.tex", date_table(dl))
    rb = load("results/checks_robust.json")
    if rb:
        write(out, "robust.tex", robust_table(rb))
    rw = load("results/reweight_check.json")
    if rw:
        cal = [rw[m]["market_right_on_average"] for m in ORDER if m in rw]
        blind = [c["worth_" + k] for c in cal for k in ("typical_price", "centred_noise", "uniform_random")]
        macro("rwYesShare", num(cal[0]["yes_share"]))
        for nm, vals, sg in (("Real", [c["worth_real_price"] for c in cal], False), ("Blind", blind, True),
                             ("Typ", [c["worth_typical_price"] for c in cal], True),
                             ("Mir", [c["worth_mirrored_as_run"] for c in cal], True)):
            macro("rw" + nm + "Lo", num(min(vals), sign=sg))
            macro("rw" + nm + "Hi", num(max(vals), sign=sg))
    fo = load("results/followed.json")
    if fo:
        a, r = fo["all_four_models_made_up_price"], fo["replication_made_up_price_total"]
        macro("fakeHalfK", str(a["closed_at_least_half"]))
        macro("fakeHalfShare", f"{100 * a['closed_at_least_half'] / a['n']:.0f}\\%")
        macro("repFollowedK", str(r["moved_toward"]))
        macro("repFollowedN", str(r["n"]))
        macro("repHalfK", str(r["closed_at_least_half"]))
        macro("realAwayTotal", str(sum(fo[m]["real_price"]["moved_away"] for m in ORDER)))
        aw = "pointed_away_from_the_real_price"
        for d, nm in ((a, "fake"), (r, "rep")):
            macro(nm + "AwayN", str(d[aw]["n"]))
            macro(nm + "AwayK", str(d[aw]["moved_toward"]))
            macro(nm + "TowardRealN", str(d["n"] - d[aw]["n"]))
            macro(nm + "BigMoveK", str(d["moved_by_at_least_0.10"]))
            macro(nm + "SmallMoveK", str(d["moved_by_at_most_0.02"]))
            macro(nm + "SmallGapK", str(d["gap_at_most_0.02"]))
    ck = load("results/checks_v5.json")
    if ck:
        checks_macros(ck)
    if tr:
        write(out, "worth.tex", worth_table(tr))
        write(out, "value.tex", value_table(tr))
        write(out, "stated_rates.tex", stated_rate_table(tr))
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print("wrote numbers.tex with", len(MACROS), "macros")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
