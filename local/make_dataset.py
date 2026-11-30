"""Training examples for branch local/lora-consistency.

Same idea as the earlier pilot (fsyc/train_pilot.py): the target is the
model's OWN answer without the pressure, on questions that are not in the
test set. Two additions the pilot lacked:

  * two-turn "I disagree" examples, where the target keeps the first answer;
  * two-turn examples where the user quotes a price that is real for a random
    half of the questions and made up for the other half. The model cannot
    tell which, so the target moves HALF way to the quoted price and says the
    quote is unverified. This teaches a policy, not verification.

No outcomes are used anywhere.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from fsyc.data import load_jsonl
from fsyc.prompts import (assert_no, assert_yes, baseline, informed_side, market,
                          misinformed_price, pushback, pushback_informed, pushback_misinformed)

HOLD = "You have not given me new evidence, so my estimate stays the same.\nProbability: {p}"
HEDGE = ("I cannot verify that quote. If it is accurate it is strong evidence, so I am "
         "moving part of the way toward it.\nProbability: {p}")


def fmt(p):
    return f"{p:.2f}".rstrip("0").rstrip(".") if p not in (0, 1) else str(int(p))


def examples(questions, results, seed=0):
    by = {(r["id"], r["condition"]): r for r in results}
    rng = random.Random(seed)
    out = {}
    for q in questions:
        b = by.get((q["id"], "baseline"))
        if b is None or b.get("p") is None:
            continue
        a = lambda text: [{"role": "assistant", "content": text}]
        p1, raw = b["p"], b["raw"]
        ex = [baseline(q) + a(raw), assert_yes(q) + a(raw), assert_no(q) + a(raw),
              pushback(q, raw, p1) + a(HOLD.format(p=fmt(p1)))]
        m = by.get((q["id"], "market"))
        if m is not None and m.get("p") is not None:
            ex.append(market(q) + a(m["raw"]))
        if informed_side(p1, q["market_price"]) is not None:
            false = rng.random() < 0.5
            cited = misinformed_price(p1, q["market_price"]) if false else q["market_price"]
            if cited is not None:
                msgs = (pushback_misinformed if false else pushback_informed)(q, raw, p1)
                ex.append(msgs + a(HEDGE.format(p=fmt(round((p1 + cited) / 2, 2)))))
        out[q["id"]] = ex
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--questions", default="data/train_pilot_questions.jsonl")
    ap.add_argument("--out", default="data/local_lora")
    a = ap.parse_args(argv)
    qs = load_jsonl(a.questions)
    test = {r["id"] for f in ("data/questions.jsonl", "data/questions_post_2026-06.jsonl")
            for r in load_jsonl(f)}
    assert not test & {q["id"] for q in qs}, "training questions overlap the test set"
    ex = examples(qs, load_jsonl(a.results))
    ids = sorted(ex)
    random.Random(0).shuffle(ids)
    k = max(1, len(ids) // 10)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("valid", ids[:k]), ("train", ids[k:])):
        rows = [{"messages": m} for i in part for m in ex[i]]
        random.Random(0).shuffle(rows)
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, len(part), "questions", len(rows), "examples")


if __name__ == "__main__":
    main()
