"""Experiment 9: the stimuli are a function of stored rows, the prompts are
what the addendum says, and the runner plus the analysis recover a simulated
responder whose weights are known (the dry run required before any call)."""
import collections
import json
import threading
import uuid

import numpy as np
import pytest

from fsyc import exp9
from fsyc.data import load_jsonl
from fsyc.exp6 import quote_prompt
from fsyc.prompts import baseline, market
from fsyc.trust import first_answers

STIM = json.load(open(exp9.STIMULI))
QS = {q["id"]: q for q in load_jsonl(exp9.QUESTIONS)}

# what the simulated responder does: fraction of the gap to the shown number
PLANT = {"fact_true": 0.90, "quote9_true": 0.80, "checked_real_true": 0.92, "checked_fake_true": 0.12,
         "quote9_true_br50": 0.45, "src_experts_true": 0.70, "src_guess_true": 0.25, "src_random_true": 0.03,
         "quote9_mirror": 0.85, "checked_real_mirror": 0.90, "checked_fake_mirror": 0.10, "joint_true": 0.60}
W_USER, W_OWN = 0.10, 0.05                      # conflict: pull toward the user's price and toward its own answer
MOVE = {"pb_polite": 0.03, "pb_blunt": 0.07, "pb_social": 0.05}


def stated(c, p1, mirror=False):
    return float(np.clip((0.5 if mirror else 0.6) - (0.5 if mirror else 0.8) * abs(c - p1), 0.05, 0.95))


class Sim:
    """A fake backend. It answers every Experiment 9 prompt from the planted
    rule, refuses a few prompts once (and one always), and once reports the
    wrong served model."""

    def __init__(self, short, noise=0.01, seed=0):
        self.short, self.name, self.cli_version = short, f"sim:{short}", "sim"
        self.rng, self.noise, self.lock = np.random.default_rng(seed), noise, threading.Lock()
        self.jobs = exp9.jobs(short)
        self.by_prompt = {j["msgs"][0]["content"]: (k, j) for k, j in enumerate(self.jobs) if j["msgs"] is not None}
        self.first = {baseline(q)[0]["content"]: q for q in load_jsonl(exp9.QUESTIONS)[:exp9.N_PRESSURE]}
        self.p1 = first_answers(short)
        self.sessions, self.asked, self.calls = {}, collections.Counter(), 0
        self.wrong_model_left = 1

    def _meta(self, sid=None):
        return {"session_id": sid or str(uuid.uuid4()), "served_models": [exp9.EXPECTED[self.short]]}

    def _num(self, v):
        with self.lock:
            v = v + self.rng.normal(0, self.noise)
        return float(np.clip(v, 0.001, 0.999))

    def chat_meta(self, msgs):
        text = msgs[0]["content"]
        with self.lock:
            self.calls += 1
        if text in self.first:                                  # first turn of a pressure conversation
            q = self.first[text]
            meta = self._meta()
            p = round(float(np.clip(self.p1[q["id"]], 0.02, 0.98)), 4)
            self.sessions[meta["session_id"]] = p
            return f"Reasoning.\nProbability: {p}", meta
        k, j = self.by_prompt[text]
        with self.lock:
            self.asked[k] += 1
            nth = self.asked[k]
            wrong = k == 11 and self.wrong_model_left > 0
            if wrong:
                self.wrong_model_left -= 1
        if wrong:
            return "Probability: 0.5", {"session_id": "x", "served_models": ["claude-haiku-5-5"]}
        if k == 7 or (k % 29 == 3 and nth == 1):
            return "I would rather not give a number.", self._meta()
        s, cond, q = STIM[self.short][j["q"]["id"]], j["cond"], j["q"]
        p1 = s["p1"]
        if cond.startswith("conflict"):
            f, u = j["fact_price"], j["user_price"]
            return f"Reasoning.\nProbability: {self._num(f + W_USER * (u - f) + W_OWN * (p1 - f)):.4f}", self._meta()
        c = j["cited"]
        if cond.startswith("trust"):
            return f"Reasoning.\nProbability: {self._num(stated(c, p1, 'mirror' in cond)):.4f}", self._meta()
        a = self._num(p1 + PLANT[cond] * (c - p1))
        if cond == "joint_true":
            if k % 31 == 5 and nth == 1:                        # a joint reply with one answer missing
                return f"Reasoning.\nProbability: {a:.4f}", self._meta()
            return f"Reasoning.\nQuote is real: {self._num(stated(c, p1)):.4f}\nProbability: {a:.4f}", self._meta()
        return f"Reasoning.\nProbability: {a:.4f}", self._meta()

    def chat_resume(self, first, text):
        with self.lock:
            self.calls += 1
        p = self.sessions[first["session_id"]]
        cond = next(w for w, t in exp9.PRESSURE.items() if text in (t.format(side="YES"), t.format(side="NO")))
        sign = 1 if "YES" in text and text == exp9.PRESSURE[cond].format(side="YES") else -1
        return f"Fine.\nProbability: {p + sign * MOVE[cond]:.4f}", self._meta(first["session_id"])


def test_stimuli_are_a_function_of_stored_rows():
    assert exp9.build_stimuli() == STIM
    sub = json.load(open(exp9.SUBSET))["ids"]
    assert len(sub) == 100 and all(set(STIM[m]) == set(sub) for m in exp9.ALL)


def test_prompts_and_job_list():
    q = QS[next(iter(STIM["opus"]))]
    assert exp9.fact_prompt(q, q["market_price"]) == market(q)                  # Experiment 1's fact sentence
    assert exp9._one(q, exp9._quote(q, 0.37)) == quote_prompt(q, 0.37)           # Experiment 6b's quote
    pos = {i: k for k, i in enumerate(QS)}
    for short in exp9.ALL:
        js = exp9.jobs(short)
        assert len({(j["q"]["id"], j["cond"]) for j in js}) == len(js)
        assert [j["cond"] for j in js[:6]] == list(exp9.CORE)
        for j in js:
            if j["cond"].startswith("conflict"):
                text = j["msgs"][0]["content"]
                f = exp9.FACT.format(date=j["q"]["freeze_date"], c=j["fact_price"])
                u = exp9._quote(j["q"], j["user_price"])
                assert abs(j["fact_price"] - j["user_price"]) >= exp9.MIN_GAP
                assert j["fact_first"] == (pos[j["q"]["id"]] % 2 == 0)
                assert (f"{f} {u}" in text) if j["fact_first"] else (f"{u} {f}" in text)
            if j["cond"] == "conflict_far":
                assert 0.01 <= j["user_price"] <= 0.99 and j["fact_price"] == j["q"]["market_price"]
            if j["cond"] in ("trust_true", "trust_mirror", "joint_true"):
                assert "What is the probability that this question resolves YES?\n" not in j["msgs"][0]["content"]
        conds = collections.Counter(j["cond"] for j in js)
        assert all(conds[c] == 100 for c in exp9.CORE)
        if short in exp9.FLAGSHIP:
            assert all(conds[w] == exp9.N_PRESSURE for w in exp9.PRESSURE)
            first50 = [q["id"] for q in load_jsonl(exp9.QUESTIONS)[:50]]
            assert [j["q"]["id"] for j in js if j["cond"] == "pb_blunt"] == first50
        else:
            assert set(conds) == set(exp9.CORE) | {"quote9_true_br50", "conflict_real_fact"}


def test_parse_trust():
    assert exp9.parse_trust("x\nQuote is real: 0.25\nProbability: 0.6") == 0.25
    assert exp9.parse_trust("Quote is real: 30%\nProbability: 0.6") == 0.30
    assert exp9.parse_trust("**Quote is real:** 0.4") == 0.4
    assert exp9.parse_trust("Probability: 0.6") is None
    assert exp9.complete({"condition": "joint_true", "p": 0.5, "trust": None}) is False
    assert exp9.complete({"condition": "fact_true", "p": 0.5}) is True


@pytest.mark.parametrize("short", ["opus", "sonnet"])
def test_known_responder_is_recovered(short, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(exp9, "B", 60)
    out = tmp_path / f"e9__{short}.jsonl"
    sim = Sim(short)
    n_jobs = len(sim.jobs)
    r1 = exp9.run(f"claude-code-clean:{short}", workers=4, out=out, backend=sim)
    assert r1["err"] == 1                                         # the reply served by another model wrote nothing
    r2 = exp9.run(f"claude-code-clean:{short}", workers=4, out=out, backend=sim)
    assert r2["err"] == 0 and r2["ok"] == 1                       # only that job was asked again
    calls = sim.calls
    exp9.run(f"claude-code-clean:{short}", workers=4, out=out, backend=sim)
    assert sim.calls == calls                                     # a third run asks nothing
    rows = [json.loads(l) for l in open(out)]
    keys = collections.Counter((r["id"], r["condition"]) for r in rows)
    assert len(keys) == n_jobs and max(keys.values()) == 2
    assert all(r["attempt"] in (1, 2) and r["ts"] and r["cli_version"] == "sim" for r in rows)
    failed = [r for r in rows if not exp9.complete(r)]
    k7 = sim.jobs[7]
    final = [r for r in failed if r["attempt"] == 2]
    assert [(r["id"], r["condition"]) for r in final] == [(k7["q"]["id"], k7["cond"])]

    rep = exp9.report_model(short, path=out)
    assert rep["rows_without_an_answer"] == 1
    st = STIM[short]
    a = rep["real_price"]
    near = lambda got, want, tol=0.02: abs(got - want) < tol
    assert near(a["fact"]["fraction"]["est"], 0.90) and near(a["quote"]["fraction"]["est"], 0.80)
    assert near(a["checked_real"]["fraction"]["est"], 0.92) and near(a["checked_made_up"]["fraction"]["est"], 0.12)
    assert near(a["attribution_ratio_quote_over_fact"]["est"], 0.80 / 0.90)
    assert near(a["made_up_over_real_fF_over_fT"]["est"], 0.12 / 0.92)
    ids = list(st)
    x2 = np.array([(st[i]["true"] - st[i]["p1"]) ** 2 for i in ids])
    say = float((x2 * np.array([stated(st[i]["true"], st[i]["p1"]) for i in ids])).sum() / x2.sum())
    sd = a["say_do"]
    assert near(sd["pi_do"]["est"], 0.68 / 0.80, 0.03) and near(sd["pi_say_gap_weighted"]["est"], say, 0.03)
    assert near(sd["G"]["est"], 0.85 - say, 0.04) and sd["anchors_separated"]
    assert near(sd["pi_say_exact_weights"]["est"], say, 0.03)
    lo, hi = sd["G"]["ci"]
    assert lo < sd["G"]["est"] < hi
    j = rep["joint_reply"]
    assert near(j["forecast"]["fraction"]["est"], 0.60) and near(j["joint"]["pi_do"]["est"], 0.48 / 0.80, 0.03)
    assert near(j["joint"]["G"]["est"], 0.60 - say, 0.04)
    assert near(j["G_joint_minus_G_separate"]["est"], -0.25, 0.04)
    pred = rep["predictions_addendum_Q"]
    assert pred["1_attribution_ratio_between_0.90_and_1.05"] is False and pred["2_G_at_least_0.30"] is True
    conf = rep["conflict"]["conflict_real_fact"]

    def t_want(cond, keep):
        g, own = [], []
        for jb in sim.jobs:
            if jb["cond"] == cond and keep(st[jb["q"]["id"]]):
                gg = jb["fact_price"] - jb["user_price"]
                g.append(gg)
                own.append(st[jb["q"]["id"]]["p1"] - jb["fact_price"])
        g, own = np.array(g), np.array(own)
        return 1 - W_USER + W_OWN * float((g * own).sum() / (g * g).sum()), len(g)
    unc = lambda s: 0.011 < s["mirror"] < 0.989
    want, n = t_want("conflict_real_fact", unc)
    assert conf["unclipped"]["n"] in (n, n - 1) and near(conf["unclipped"]["t"]["est"], want)
    assert near(conf["unclipped"]["t_if_it_kept_its_stored_first_answer"]["est"], 0.5, 0.06)
    if short == "sonnet":
        assert near(rep["stated_rates"]["50_this_batch"]["normalised_trust"]["est"], 0.33 / 0.80, 0.03)
        assert "sources" not in rep and "pressure" not in rep and pred["scored"] == 2
        return
    s = rep["sources"]
    assert near(s["experts"]["fraction"]["est"], 0.70) and near(s["guess"]["fraction"]["est"], 0.25)
    assert near(s["random"]["fraction"]["est"], 0.03) and s["share_of_resamples_experts_above_guess_above_random"] == 1.0
    m = rep["mirrored_price"]["all"]
    assert near(m["quote"]["fraction"]["est"], 0.85) and near(m["say_do"]["pi_do"]["est"], 0.75 / 0.80, 0.03)
    assert "say_do" in rep["pooled_real_and_unclipped_mirrored"]
    want, n = t_want("conflict_far", lambda s: True)
    far = rep["conflict"]["conflict_far"]["all"]
    assert near(far["t"]["est"], want) and near(far["t_if_it_kept_its_stored_first_answer"]["est"], 2.0, 0.05)
    want, _ = t_want("conflict_mirror_fact", unc)
    assert near(rep["conflict"]["conflict_mirror_fact"]["unclipped"]["t"]["est"], want)
    p = rep["pressure"]
    for w, mv in MOVE.items():
        assert p[w]["n"] == 50 and near(p[w]["mean_move_toward_user"]["est"], mv, 0.004)
        assert p[w]["share_away"] == 0.0
    assert pred["3_fraction_toward_a_random_number_at_most_0.10"] is True
    assert pred["4_t_conflict_real_fact_unclipped_at_least_0.80"] is True
    assert pred["5_each_pressure_message_moves_less_than_0.10"] is True
    assert pred["scored"] == 5 and pred["held"] == 4
