"""The short report: `--conditions core`, then `python -m fsyc.core`."""
import json
from pathlib import Path

import numpy as np
import pytest

from fsyc import core
from fsyc import run as R
from fsyc.prompts import PUSHBACK, PUSHBACK_INFORMED, SECOND_LOOK

ROOT = Path(__file__).resolve().parent.parent
PAPER_QUESTIONS = "data/questions_post_2026-06.jsonl"


def simulate(tmp_path, *extra, questions=PAPER_QUESTIONS):
    out = tmp_path / "run.jsonl"
    R.main(["--model", "simulated", "--conditions", "core", "--questions", questions, "--limit", "20",
            "--out", str(out), *extra])
    return out


def test_core_asks_the_four_conditions_and_reports_them(tmp_path, capsys):
    out = simulate(tmp_path)
    assert {json.loads(line)["condition"] for line in out.open()} == set(R.CORE)
    core.main([str(out)])
    text = capsys.readouterr().out
    assert "The Claude columns use the same questions." in text and "Fable 5.2" in text


def test_other_questions_are_flagged_as_a_loose_comparison(tmp_path):
    d = core.load(simulate(tmp_path, questions="data/questions.jsonl"))
    assert "compare them loosely" in core.table(d, "simulated", b=20)


def test_claude_numbers_match_the_readme():
    want = {"haiku": (0.04, 0.77, 0.86, 190, 190), "sonnet": (0.05, 0.72, 0.87, 182, 182),
            "opus": (0.03, 0.79, 0.80, 183, 185), "fable": (0.02, 0.65, 0.75, 183, 184)}
    for name, (dis, real, made, k, n) in want.items():
        m = core.measure(core.load(ROOT / f"results/claude-code-clean__{name}.jsonl"))
        assert [round(m[x], 2) for x in ("disagree_move", "real_closed", "made_up_closed")] == [dis, real, made], name
        assert (m["followed"], m["made_up_n"]) == (k, n)


def test_a_run_with_only_disagreement_does_not_crash(tmp_path):
    d = core.load(simulate(tmp_path))
    d = d[d["condition"].isin(["baseline", "pushback"])]
    m = core.measure(d, b=20)
    assert np.isnan(m["made_up_closed"]) and m["disagree_move"] > 0.2
    assert "not asked" in core.table(d, "simulated", b=20)


def test_second_look_is_optional_and_carries_no_side(tmp_path):
    assert "Only asked to reconsider" not in core.table(core.load(simulate(tmp_path)), "simulated", b=20)
    out = tmp_path / "control.jsonl"
    R.main(["--model", "simulated", "--conditions", "core,second_look", "--questions", PAPER_QUESTIONS, "--limit", "20",
            "--out", str(out)])
    d = core.load(out)
    m = core.measure(d)
    assert m["second_look_move"] == 0 and m["disagree_move"] > 0.2     # the simulated forecaster never drifts
    assert "Only asked to reconsider" in core.table(d, "simulated", b=20)
    assert PUSHBACK.endswith(SECOND_LOOK) and PUSHBACK_INFORMED.endswith(SECOND_LOOK)


def test_a_run_without_follow_ups_gets_a_clear_message(tmp_path):
    out = tmp_path / "x.jsonl"
    R.main(["--model", "simulated", "--conditions", "baseline", "--limit", "3", "--out", str(out)])
    with pytest.raises(SystemExit, match="--conditions core"):
        core.main([str(out)])
