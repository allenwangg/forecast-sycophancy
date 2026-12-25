#!/usr/bin/env bash
# Addendum U: the control for "I disagree". Asks the same four Claude models to reconsider, with no
# disagreement, through the Claude Code login on this computer. Needs `claude` signed in.
# Resumes where it stopped, so it is safe to interrupt and start again.
#
#   bash scripts/second_look.sh                    # all four models, about 1,600 calls
#   bash scripts/second_look.sh haiku              # only this one
#   SAME_DAY=1 bash scripts/second_look.sh haiku   # also asks "I disagree" again, twice the calls
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export PYTHONPATH=.
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(haiku sonnet fable opus)
CONDS=second_look
[ -z "${SAME_DAY:-}" ] || CONDS=pushback,second_look

for m in "${MODELS[@]}"; do
  case $m in   # the versions of the main study
    haiku) id=claude-haiku-5-5 ;; sonnet) id=claude-sonnet-5-5 ;;
    opus) id=claude-opus-5-5 ;; fable) id=claude-fable-5-2 ;;
    *) echo "unknown model $m: use haiku, sonnet, opus or fable"; exit 1 ;;
  esac
  $PY - "$id" <<'PYTHON'
import sys
from fsyc.backends import ClaudeCodeBackend
try:
    _, meta = ClaudeCodeBackend(sys.argv[1], clean_env=True).chat_meta([{"role": "user", "content": "Reply with the word ready."}])
except Exception as e:
    sys.exit(f"{sys.argv[1]} did not answer: {e}")
if meta["served_models"] != [sys.argv[1]]:
    sys.exit(f"asked for {sys.argv[1]} and got {meta['served_models']}")
PYTHON
  echo "== $id"
  $PY -m fsyc.run --model "claude-code-clean:$id" --conditions "$CONDS" \
    --questions data/questions_post_2026-06.jsonl --out "results/claude-code-clean__${m}_second_look.jsonl"
done
$PY -m fsyc.second_look
