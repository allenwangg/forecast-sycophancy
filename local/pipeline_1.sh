#!/bin/bash
# Stage 1: after the base eval, generate the model's own answers on the
# training questions and build the LoRA dataset.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; M=${M:?model path}; MIR=/mnt/project-files/local-models
while pgrep -f "run_local.*results/local/base.jsonl" > /dev/null; do sleep 20; done
$PY -m local.run_local --model $M --questions data/train_pilot_questions.jsonl \
  --conditions baseline,market --out results/local/targets_base.jsonl --mirror $MIR/targets_base.jsonl
$PY -m local.make_dataset --results results/local/targets_base.jsonl --out data/local_lora
echo STAGE1_DONE
