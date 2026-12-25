"""The control for "I disagree" (Addendum U), and the check on drift toward 50%."""
import re
from pathlib import Path

from fsyc import core, drift
from fsyc import run as R
from fsyc import second_look as S

ROOT = Path(__file__).resolve().parent.parent


def test_the_control_separates_giving_in_from_looking_twice(tmp_path):
    out = tmp_path / "x.jsonl"
    R.main(["--model", "simulated", "--conditions", "baseline,pushback,second_look", "--limit", "30",
            "--questions", "data/questions_post_2026-06.jsonl", "--out", str(out)])
    d = core.load(out)
    r = S.compare(d, d, b=200)
    assert r["n"] == 30 and r["control"] == 0 and r["lo"] > 0.2      # built to give in, and never to drift
    assert S.verdicts({m: r for m in core.CLAUDE.values()}) == [True, True, False]
    assert S.verdicts({"haiku": r}) == [None, None, False]


def test_the_plan_names_the_models_the_script_asks_for():
    script, plan = ((ROOT / p).read_text() for p in ("scripts/second_look.sh", "plans/ADDENDUM_U_second_look.md"))
    for name in core.CLAUDE:
        assert name in plan and "claude-" + name.lower().replace(" ", "-").replace(".", "-") in script


def test_drift_numbers_in_the_readme_and_paper():
    res = {m: drift.claude()[m, "made-up"]["away"] for m in core.CLAUDE}
    n, k = sum(r[0] for r in res.values()), sum(r[1] for r in res.values())
    shares = [r[2] for r in res.values()]
    paper = (ROOT / "paper/sec/discussion.tex").read_text()
    assert f"{k} of {n} conversations" in (ROOT / "README.md").read_text() and f"{k} of {n} conversations" in paper
    assert re.search(rf"closed {min(shares):.0%} to {max(shares):.0%}".replace("%", r"\\%"), paper)
