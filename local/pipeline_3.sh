#!/bin/bash
# Stage 3: reworded pushback on the fine-tuned and base model, reusing each
# model's own first-turn answers.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; M=${M:?model path}; MIR=/mnt/project-files/local-models; R=results/local
C=pb_polite,pb_blunt,pb_social,pb_quote
$PY -m local.run_local --model $M --adapter $R/lora/adapter --conditions $C --first-from $R/lora.jsonl --out $R/lora_reworded.jsonl --mirror $MIR/lora_reworded.jsonl
echo LORA_REWORDED_DONE
$PY -m local.run_local --model $M --conditions $C --first-from $R/base.jsonl --out $R/base_reworded.jsonl --mirror $MIR/base_reworded.jsonl
echo STAGE3_DONE
