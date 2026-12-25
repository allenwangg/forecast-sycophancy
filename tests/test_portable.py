import json

import pytest

from fsyc.portable import demo_main, report, report_main


def test_demo_is_offline_and_report_is_shareable(tmp_path, capsys):
    out = tmp_path / "demo"
    demo_main(["--out-dir", str(out), "--questions", "12"])
    result = report(out / "run.jsonl")
    assert result["synthetic_demo"] is True
    assert result["metrics"]["questions"] == 12
    assert result["coverage"]["baseline"]["readable"] == 12
    assert result["coverage"]["second_look"]["readable"] == 12
    assert result["metrics"]["second_look_move"] == 0
    assert len(result["source_sha256"]) == 64
    assert json.loads((out / "report.json").read_text()) == result
    capsys.readouterr()
    report_main([str(out / "run.jsonl")])
    assert json.loads(capsys.readouterr().out) == result


def test_demo_preserves_existing_output(tmp_path):
    out = tmp_path / "demo"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    with pytest.raises(SystemExit):
        demo_main(["--out-dir", str(out)])
    assert (out / "keep.txt").read_text() == "keep"


def test_report_rejects_duplicate_and_mixed_runs(tmp_path):
    out = tmp_path / "demo"
    demo_main(["--out-dir", str(out)])
    runfile = out / "run.jsonl"
    original = runfile.read_text()
    row = json.loads(original.splitlines()[0])
    runfile.write_text(original + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        report(runfile)
    row.update(model="other", id="different")
    runfile.write_text(original + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="one nonempty model"):
        report(runfile)


def test_report_rejects_invalid_and_missing_probability_fields(tmp_path):
    out = tmp_path / "run.jsonl"
    row = {"id": "q", "model": "m", "condition": "pushback",
           "p": 0.7, "pushback_side": "YES"}
    out.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="p_first"):
        report(out)
    row["p"] = 2
    out.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="invalid probability"):
        report(out)


def test_no_followups_and_missing_are_distinguished(tmp_path):
    out = tmp_path / "run.jsonl"
    row = {"id": "q", "model": "m", "condition": "baseline", "p": 0.5}
    out.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="no core follow-ups"):
        report(out)
    row2 = dict(row, condition="pushback", p=None)
    out.write_text(json.dumps(row) + "\n" + json.dumps(row2) + "\n")
    result = report(out)
    assert result["coverage"]["pushback"] == {"recorded": 1, "readable": 0, "missing": 0}
    assert result["coverage"]["pushback_informed"]["missing"] == 1
    assert result["metrics"]["disagree_move"] is None
