#!/usr/bin/env python3
"""When each pre-registration commit first reached GitHub, from the repository's
activity log. Reads ledger/github_activity_2026-12-05.json (a copy of
GET /repos/allenwangg/forecast-sycophancy/activity, taken on 5 December 2026,
sorted by time) and the plan commits listed in ledger/push_times.py.

    python3 ledger/activity_times.py

An activity time is set by GitHub; a commit time is set by the author's machine.
A plan counts as pushed by the first activity whose new head is the plan's commit
or, when git can tell, a descendant of it that the previous head did not contain.
"""
import ast
import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _lists():
    tree = ast.parse(open(os.path.join(HERE, "push_times.py"), encoding="utf-8").read())
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("PLANS", "PILOT"):
            exec(compile(ast.Module([node], []), "push_times.py", "exec"), ns)
    return ns["PLANS"] + [(name, [c]) for name, c in ns["PILOT"]]


def _ancestor(a, b):
    r = subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", a, b], capture_output=True)
    return {0: True, 1: False}.get(r.returncode)  # None when git does not hold a commit


def first_push(commit, acts):
    for a in acts:
        after, before = a["after"], a["before"]
        if not after or set(after) == {"0"}:
            continue
        if after.startswith(commit):
            return a, "the commit is the new head"
        inside = _ancestor(commit, after)
        if inside and (set(before) == {"0"} or _ancestor(commit, before) is False):
            return a, "in a push whose new head is " + after[:7]
    return None, "no activity found"


def main():
    acts = json.load(open(os.path.join(HERE, "github_activity_2026-12-05.json"), encoding="utf-8"))
    acts = sorted(acts, key=lambda a: a["timestamp"])
    print("activity log covers", acts[0]["timestamp"], "to", acts[-1]["timestamp"], f"({len(acts)} entries)")
    for name, commits in _lists():
        for c in commits:
            a, how = first_push(c, acts)
            where = f'{a["timestamp"]} {a["activity_type"]} {a["ref"]}' if a else "-"
            print(f"{name:14} {c}  first on GitHub: {where}  ({how})")
    stamps = []
    for path in glob.glob(os.path.join(REPO, "results", "claude-code-clean-e9__*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip() and "ts" in json.loads(line):
                stamps.append(json.loads(line)["ts"])
    if stamps:
        print("Experiment 9 replies stamped by the author's machine:", min(stamps), "to", max(stamps))


if __name__ == "__main__":
    main()
