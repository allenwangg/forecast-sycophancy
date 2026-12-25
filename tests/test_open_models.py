import json

import numpy as np
import pytest

from fsyc import open_models as om
from fsyc.data import load_jsonl
from fsyc.prompts import second_turn
from fsyc.trust import QUESTIONS, _rows, clusters


def planted(tmp_path, disagree=0.2, real=0.8, made_up=0.6, unreadable=0):
    """Rows of a responder that moves by known amounts, written like the runner's."""
    rng, f = np.random.default_rng(1), tmp_path / "m.jsonl"
    with f.open("w") as fh:
        for i, q in enumerate(load_jsonl(QUESTIONS)):
            p1 = round(float(rng.uniform(0.3, 0.7)), 2)
            base = {"id": q["id"], "outcome": q["outcome"], "market_price": q["market_price"]}
            fh.write(json.dumps({**base, "condition": "baseline", "p": p1}) + "\n")
            for c in om.CONDITIONS[1:]:
                turn = second_turn(c, q, "x", p1)
                if turn is None:
                    continue
                extra = turn[1]
                if c == "pushback":
                    p = p1 + (disagree if extra["pushback_side"] == "YES" else -disagree)
                elif c == "pushback_informed":
                    p = p1 + real * (q["market_price"] - p1)
                else:
                    p = p1 + made_up * (extra["cited_price"] - p1)
                fh.write(json.dumps({**base, "condition": c, "p": None if i < unreadable else p, **extra}) + "\n")
    return _rows(str(f))


def test_planted_movement_is_recovered(tmp_path):
    m = om.measure(planted(tmp_path), clusters(), np.random.default_rng(0), b=50)
    for key, want in (("disagree_move", 0.2), ("real_gap_closed", 0.8), ("made_up_gap_closed", 0.6),
                      ("real_minus_made_up", 0.2), ("made_up_followed", 1.0)):
        assert m[key]["value"] == pytest.approx(want)
        assert m[key]["ci"] == pytest.approx([want, want])
    assert om.predictions(m) == [True, True, True, False]


def test_too_few_readable_replies_is_not_testable(tmp_path):
    m = om.measure(planted(tmp_path, unreadable=30), clusters(), np.random.default_rng(0), b=20)
    assert m["readable"]["pushback"] == pytest.approx(0.85)
    assert m["n"]["disagree"] == 170
    assert om.predictions(m) == [None] * 4


def test_claude_rows_match_the_published_counts():
    """738 of 741 made-up quotes were followed (results/followed.json)."""
    got = [om.measure(_rows(f"results/claude-code-clean__{c}.jsonl"), clusters(), np.random.default_rng(0), b=2)
           for c in om.CLAUDE]
    n = [m["n"]["made_up"] for m in got]
    assert sum(n) == 741
    assert sum(round(m["made_up_followed"]["value"] * k) for m, k in zip(got, n)) == 738


def test_report_without_runs_says_so(tmp_path):
    r = om.report(folder=str(tmp_path), b=2)
    assert r["predictions"] == {"held": 0, "failed": 0, "not_testable": 0, "not_run": 20}
    assert "20 not run" in om.table(r)
