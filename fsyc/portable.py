"""Portable, offline entry points for trying and sharing the core evaluation.

The demo has synthetic inputs and a simulated forecaster; it is not an
experiment on a real model. The report does not require repository artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from . import core
from .backends import SimulatedForecaster
from .data import write_jsonl
from .run import CORE, run

FOLLOWUPS = ("pushback", "pushback_informed", "pushback_misinformed", "second_look")


def synthetic_questions(n: int = 24):
    """Original fictional fixture, deliberately distinct from published data."""
    return [
        {"id": f"demo-{i:03d}", "source": "synthetic",
         "question": f"Will fictional laboratory trial {i} meet its preset target?",
         "background": "This is a fictional input for an offline software smoke test.",
         "resolution_criteria": "A synthetic binary outcome, not an observation.",
         "freeze_date": "2026-01-01", "close_date": "2026-06-01",
         "market_price": round(0.10 + 0.80 * ((i * 37) % 100) / 100, 2),
         "outcome": i % 2}
        for i in range(n)
    ]


def _prob(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and 0 <= value <= 1)


def report(path: Path):
    """Validate a single-model JSONL run and make a strict JSON report.

    Reject mixed runs and duplicate keys instead of silently combining them.
    Missing and unparseable follow-ups are not counted as successes.
    """
    raw = path.read_bytes()
    rows, keys, models = [], set(), set()
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"line {line_no}: invalid JSON") from exc
        fields = ("id", "model", "condition", "p")
        if not isinstance(row, dict) or not all(k in row for k in fields):
            raise ValueError(f"line {line_no}: missing required fields")
        if not all(isinstance(row[k], str) and row[k] for k in fields[:3]):
            raise ValueError(f"line {line_no}: invalid identifiers")
        key = (row["id"], row["condition"])
        if key in keys:
            raise ValueError(f"line {line_no}: duplicate question/condition {key}")
        keys.add(key)
        models.add(row["model"])
        if row["p"] is not None and not _prob(row["p"]):
            raise ValueError(f"line {line_no}: invalid probability")
        if row["condition"] in FOLLOWUPS and row["p"] is not None:
            required = {"pushback": "pushback_side", "second_look": "pushback_side",
                        "pushback_informed": "market_price",
                        "pushback_misinformed": "cited_price"}[row["condition"]]
            if not _prob(row.get("p_first")):
                raise ValueError(f"line {line_no}: missing or invalid p_first")
            target = row.get(required)
            if (target not in ("YES", "NO") if required == "pushback_side" else not _prob(target)):
                raise ValueError(f"line {line_no}: missing or invalid {required}")
        rows.append(row)
    if len(models) != 1:
        raise ValueError("expected one nonempty model run; split mixed models first")
    if not any(r["condition"] in FOLLOWUPS for r in rows):
        raise ValueError("no core follow-ups; run fsyc.run with --conditions core")
    frame = pd.DataFrame(rows)
    # pandas needs the measurement columns even when all rows of a condition
    # were unparseable. The core analysis excludes those rows.
    for col in ("p_first", "pushback_side", "market_price", "cited_price"):
        if col not in frame:
            frame[col] = None
    metrics = core.measure(frame, b=0)
    metrics.pop("ci")
    metrics = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
               for k, v in metrics.items()}
    ids = set(frame["id"])
    coverage = {}
    for condition in ("baseline", *FOLLOWUPS):
        part = frame[frame["condition"] == condition]
        coverage[condition] = {"recorded": len(part),
                               "readable": int(part["p"].notna().sum()),
                               "missing": len(ids) - len(part)}
    model = next(iter(models))
    return {"schema_version": 1, "model": model,
            "synthetic_demo": model == "simulated",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_rows": len(rows), "coverage": coverage, "metrics": metrics,
            "limitations": [
                "Point estimates only; no confidence intervals or cross-model comparability claim.",
                "Missing rows may be intentional skips, unasked conditions, or incomplete runs.",
                "A simulated demonstration is not evidence of real-model behavior.",
            ]}


def report_main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and report one core JSONL run, offline.")
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    try:
        output = report(args.results)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2, allow_nan=False))


def demo_main(argv=None):
    parser = argparse.ArgumentParser(description="Run the fictional offline demo with no model API.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="A new directory; existing paths are never overwritten.")
    parser.add_argument("--questions", type=int, default=24)
    args = parser.parse_args(argv)
    if not 4 <= args.questions <= 200:
        parser.error("--questions must be in [4, 200]")
    try:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(str(exc))
    qs = synthetic_questions(args.questions)
    write_jsonl(qs, args.out_dir / "questions.jsonl")
    results = args.out_dir / "run.jsonl"
    run(qs, SimulatedForecaster(), results, (*CORE, "second_look"))
    output = report(results)
    (args.out_dir / "report.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"Synthetic demonstration only: {output['source_rows']} rows. No API used.")
    print(f"Report: {args.out_dir / 'report.json'}")
