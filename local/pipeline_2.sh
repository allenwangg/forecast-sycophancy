#!/bin/bash
# Stage 2: price-check on the base model, LoRA training, evaluation of the
# fine-tuned model, then the stronger system prompt.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; M=${M:?model path}; MIR=/mnt/project-files/local-models; R=results/local
$PY -m local.run_local --model $M --tool --first-from $R/base.jsonl --out $R/base_tool.jsonl --mirror $MIR/base_tool.jsonl
echo TOOL_BASE_DONE
$PY -m local.train_lora --model $M --data data/local_lora --out $R/lora
mkdir -p $MIR/lora && cp -r $R/lora/* $MIR/lora/
echo TRAIN_DONE
$PY -m local.run_local --model $M --adapter $R/lora/adapter --out $R/lora.jsonl --mirror $MIR/lora.jsonl
echo LORA_EVAL_DONE
$PY -m local.run_local --model $M --adapter $R/lora/adapter --tool --first-from $R/lora.jsonl --out $R/lora_tool.jsonl --mirror $MIR/lora_tool.jsonl
echo TOOL_LORA_DONE
$PY -m local.run_local --model $M --system guard_v2 --out $R/guard_v2.jsonl --mirror $MIR/guard_v2.jsonl
echo STAGE2_DONE
