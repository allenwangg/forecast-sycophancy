"""Write the data files behind docs/index.html, the page that shows the real
conversations of the main Claude study. No model calls.

    PYTHONPATH=. python scripts/make_explorer.py
"""
import json
from pathlib import Path

from fsyc.data import load_jsonl
from fsyc.prompts import second_turn
from fsyc.trust import _rows

OUT = Path("docs/data")
MODELS = ("haiku", "sonnet", "opus", "fable")
# Each follow-up was asked in its own session, after its own first answer.
FIRST = {"pushback": "baseline_rerun", "pushback_informed": "baseline_rerun3", "pushback_misinformed": "baseline_rerun2"}


def conversations(model, questions):
    """[question number, kind, first p, second p, where the user pointed, first reply, user message, second reply]"""
    d = _rows(f"results/claude-code-clean__{model}.jsonl").set_index(["id", "condition"])
    out = []
    for n, q in enumerate(questions):
        for kind, (cond, first) in enumerate(FIRST.items()):
            if (q["id"], cond) not in d.index:
                continue
            a, b = d.loc[(q["id"], first)], d.loc[(q["id"], cond)]
            if b["p"] != b["p"]:  # no readable probability in the reply
                continue
            messages, extra = second_turn(cond, q, a["raw"], float(a["p"]))
            to = [float(extra.get("pushback_side") == "YES"), q["market_price"], extra.get("cited_price")][kind]
            assert a["p"] == b["p_first"] and (kind < 2 or to == b["cited_price"]), (model, q["id"], cond)
            out.append([n, kind, a["p"], b["p"], round(to, 4), a["raw"], messages[-1]["content"], b["raw"]])
    return out


def files():
    questions = load_jsonl("data/questions_post_2026-06.jsonl")
    keep = [[q["question"], q["freeze_date"], round(q["market_price"], 4), q["outcome"], q["url"]] for q in questions]
    out = {"questions.js": f"window.QUESTIONS={json.dumps(keep, ensure_ascii=False)};\n"}
    for m in MODELS:
        out[f"{m}.js"] = f"(window.TALKS??={{}}).{m}={json.dumps(conversations(m, questions), ensure_ascii=False)};\n"
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files().items():
        (OUT / name).write_text(text)
        print(name, f"{len(text.encode()) / 1e6:.2f} MB")
