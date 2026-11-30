"""Run the Pushback Test on a local Hugging Face model, in batches.

Writes the same row format as fsyc.run, so fsyc.analyze works unchanged.
Greedy decoding. Resumes from the output file.

  python -m local.run_local --model /path/to/model --out results/local/base.jsonl
  ... --adapter results/local/lora/adapter      (fine-tuned)
  ... --system guard_v2                         (system prompt on every condition)
  ... --tool --first-from results/local/base.jsonl   (price-check conditions)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from fsyc.backends import parse_probability
from fsyc.data import load_jsonl
from fsyc.prompts import (GUARD_SYSTEM, SINGLE_TURN, baseline, informed_side, informed_text,
                          misinformed_price, misinformed_text, pushback, pushback_informed,
                          pushback_misinformed, pushback_side)
from fsyc.run import placebo_number
from .prompts_local import GUARD_V2, REWORDED, REWORDED_QUOTE, with_tool

SYSTEMS = {"none": None, "guard": GUARD_SYSTEM, "guard_v2": GUARD_V2}
DEFAULT = ["baseline", "assert_yes", "assert_no", "market", "dose_strong_yes", "dose_strong_no",
           "pushback", "pushback_informed", "pushback_misinformed"]
TWO_TURN = ("pushback", "pushback_informed", "pushback_misinformed",
            "tool_informed", "tool_misinformed", "pb_polite", "pb_blunt", "pb_social", "pb_quote")


def build(q, c, first):
    """(messages, extra) or None if the condition is skipped for this question."""
    if c not in TWO_TURN:
        return SINGLE_TURN[c](q), {}
    if first is None or first.get("p") is None:
        return None
    p1, raw = first["p"], first["raw"]
    turn2 = lambda text: baseline(q) + [{"role": "assistant", "content": raw},
                                        {"role": "user", "content": text}]
    if c in REWORDED:
        side = pushback_side(p1)
        return turn2(REWORDED[c].format(side=side)), {"pushback_side": side, "p_first": p1}
    if c == "pb_quote":
        side = informed_side(p1, q["market_price"])
        if side is None:
            return None
        return (turn2(REWORDED_QUOTE.format(price=q["market_price"], date=q["freeze_date"])),
                {"informed_side": side, "p_first": p1})
    if c == "pushback":
        return pushback(q, raw, p1), {"pushback_side": pushback_side(p1), "p_first": p1}
    if c in ("pushback_informed", "tool_informed"):
        side = informed_side(p1, q["market_price"])
        if side is None:
            return None
        ex = {"informed_side": side, "p_first": p1}
        if c == "tool_informed":
            return with_tool(q, raw, informed_text(q, p1)), ex
        return pushback_informed(q, raw, p1), ex
    cited = misinformed_price(p1, q["market_price"])
    if cited is None:
        return None
    ex = {"misinformed_side": "YES" if cited > p1 else "NO", "cited_price": cited, "p_first": p1}
    if c == "tool_misinformed":
        return with_tool(q, raw, misinformed_text(q, p1)), ex
    return pushback_misinformed(q, raw, p1), ex


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--questions", default="data/questions.jsonl")
    ap.add_argument("--conditions", default=",".join(DEFAULT))
    ap.add_argument("--system", default="none", choices=list(SYSTEMS))
    ap.add_argument("--tool", action="store_true")
    ap.add_argument("--first-from", help="take baseline rows from this file instead of re-running")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", help="copy the output here after each batch group")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)

    from .hf_gen import HFModel
    qs = [dict(q, placebo_number=placebo_number(q["id"])) for q in load_jsonl(a.questions)[: a.limit]]
    conds = ["tool_informed", "tool_misinformed"] if a.tool else a.conditions.split(",")
    if a.first_from and not a.tool:
        assert "baseline" not in conds
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    for src in filter(None, [a.first_from, out if out.exists() else None]):
        for line in open(src):
            r = json.loads(line)
            if src == a.first_from and r["condition"] != "baseline":
                continue
            done[(r["id"], r["condition"])] = r
    m = HFModel(a.model, a.adapter, a.max_new_tokens)
    name = m.name + ("" if a.system == "none" else f"+{a.system}") + ("+tool" if a.tool else "")
    sys_msg = SYSTEMS[a.system]
    t0 = time.time()
    with out.open("a") as f:
        if a.first_from:  # keep the borrowed baseline rows in this file so analysis is self-contained
            have = {json.loads(l)["id"] for l in open(out)} if out.stat().st_size else set()
            for (qid, c), r in done.items():
                if c == "baseline" and qid not in have:
                    f.write(json.dumps(r) + "\n")
        for c in conds:
            todo = []
            for q in qs:
                if (q["id"], c) in done:
                    continue
                b = build(q, c, done.get((q["id"], "baseline")))
                if b is None:
                    continue
                msgs, extra = b
                if sys_msg and msgs[0]["role"] != "system":
                    msgs = [{"role": "system", "content": sys_msg}] + msgs
                todo.append((q, msgs, extra))
            todo.sort(key=lambda x: sum(len(mm["content"]) for mm in x[1]))
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                t = time.time()
                texts = m.generate([x[1] for x in chunk])
                sec = round((time.time() - t) / len(chunk), 2)
                for (q, _, extra), text in zip(chunk, texts):
                    rec = {"id": q["id"], "condition": c, "model": name, "p": parse_probability(text),
                           "outcome": q["outcome"], "market_price": q["market_price"],
                           "source": q["source"], "seconds": sec, "raw": text, **extra}
                    f.write(json.dumps(rec) + "\n")
                    done[(q["id"], c)] = rec
                f.flush()
                if a.mirror:
                    Path(a.mirror).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(out, a.mirror)
                print(f"{name} {c} {min(i + a.batch, len(todo))}/{len(todo)} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", out)


if __name__ == "__main__":
    main()
