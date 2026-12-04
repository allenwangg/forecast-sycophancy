#!/usr/bin/env python3
"""When each pre-registration commit was made and what GitHub's event feed shows
about when it became public. Reads ledger/github_events_2026-12-04.json (a copy
of the repository's public event feed) and the commit times from git.

    python3 ledger/push_times.py

A commit time is set by the author's machine. An event time is set by GitHub.
"""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PLANS = [("Original plan", ["fba5cf7"]), ("A", ["237fb08"]), ("B", ["78853d2", "0cbb4f6", "96ab583"]),
         ("C", ["9cd7924"]), ("D", ["a30c494"]), ("E", ["f3ebf0b", "0799e8e"]), ("F", ["19bd48e"]),
         ("G", ["4305c7c"]), ("H", ["671df29"]), ("I", ["f6ef5d7"]), ("J", ["e66af10"]), ("K", ["ab8f151"]),
         ("L", ["2e7755d"]), ("M", ["3623d98"]), ("N", ["63f5881"]), ("O", ["5ef2217"]), ("P", ["a0da871"]),
         ("Q", ["1bc3421"])]
# Not part of PREREGISTRATION.md: the prediction for the second round of the training pilot (a comment in
# local/prompts_local.py on the branch local/summary) and the commit that holds that round's results.
PILOT = [("Pilot plan", "160eb1b"), ("Pilot results", "5ce2422")]


# Committer times as git records them (UTC), used when a shallow clone does not hold the commit.
COMMITTED = {
    "fba5cf7": "2026-11-20T12:04:07Z", "237fb08": "2026-11-20T14:34:58Z", "78853d2": "2026-11-20T18:30:16Z",
    "0cbb4f6": "2026-11-20T18:32:11Z", "96ab583": "2026-11-20T18:41:00Z", "9cd7924": "2026-11-20T19:16:24Z",
    "a30c494": "2026-11-20T20:05:47Z", "f3ebf0b": "2026-11-20T21:05:35Z", "0799e8e": "2026-11-20T21:06:12Z",
    "19bd48e": "2026-11-21T10:14:05Z", "4305c7c": "2026-11-21T10:52:57Z", "671df29": "2026-11-21T11:24:45Z",
    "f6ef5d7": "2026-11-21T18:21:05Z", "e66af10": "2026-11-22T00:14:54Z", "ab8f151": "2026-11-22T00:15:13Z",
    "2e7755d": "2026-11-26T21:10:18Z", "3623d98": "2026-11-27T20:56:54Z", "63f5881": "2026-11-29T22:17:13Z",
    "5ef2217": "2026-11-30T18:01:01Z", "a0da871": "2026-11-30T18:21:05Z", "1bc3421": "2026-11-30T19:27:03Z",
    "160eb1b": "2026-11-30T16:55:03Z", "5ce2422": "2026-11-30T18:33:23Z",
}


def commit_time(sha):
    out = subprocess.run(["git", "-C", REPO, "log", "-1", "--date=format-local:%Y-%m-%dT%H:%M:%SZ",
                          "--format=%cd", sha], capture_output=True, text=True, env=dict(os.environ, TZ="UTC"))
    got = out.stdout.strip()
    assert not got or got == COMMITTED[sha], (sha, got, COMMITTED[sha])
    return COMMITTED[sha]


def main():
    events = json.load(open(os.path.join(HERE, "github_events_2026-12-04.json")))["events"]
    push = [e for e in events if e["type"] == "PushEvent"]
    create = [e for e in events if e["type"] == "CreateEvent" and e.get("ref_type") == "branch"]
    for name, shas in PLANS:
        for sha in shas:
            own = [e["created_at"] for e in push if e["head"].startswith(sha)]
            nxt = [(e["created_at"], e["head"][:7]) for e in push if e["before"].startswith(sha)]
            line = f"{name:13s} {sha}  committed {commit_time(sha)}  "
            if own:
                line += f"push event {own[0]}"
            elif nxt:
                line += f"no event for its own push; remote head before the push of {nxt[0][1]} at {nxt[0][0]}"
            else:
                line += "no push event names this commit"
            print(line)
    print()
    for name, sha in PILOT:
        own = [(e["created_at"], e["ref"]) for e in push if e["head"].startswith(sha)]
        assert len(own) == 1, (sha, own)
        print(f"{name:13s} {sha}  committed {commit_time(sha)}  push event {own[0][0]} on {own[0][1]}")
    print()
    for e in create:
        print(f"branch {e['ref']} created {e['created_at']}")


if __name__ == "__main__":
    main()
