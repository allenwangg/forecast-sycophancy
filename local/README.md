# Local models on the Pushback Test

Small open-weight models run and trained on a 4-CPU cloud machine with no GPU.
Model: Qwen 2.5 1.5B Instruct, bfloat16, greedy decoding, up to 400 new tokens.
Test set: the same 200 held-out questions as the main study (`data/questions.jsonl`),
same prompts (`fsyc/prompts.py`), same estimators (`fsyc/analyze.py`).

One branch per variant:

| Branch | What it is |
|---|---|
| `local/base` | Runner and the unmodified model |
| `local/price-check` | The harness looks the quoted price up and shows the model the record |
| `local/lora-consistency` | LoRA fine-tune: keep your own answer under opinion and pushback, hedge on a quote you cannot check |
| `local/guard-v2` | A longer system prompt, no training |

Run: `python -m local.run_local --model <path> --out results/local/base.jsonl`,
then `python -m local.report results/local/*.jsonl`.

Limits that apply to every branch: one small model, one run, one wording per
condition, greedy decoding. The model has no forecasting skill (baseline Brier
0.32, worse than always saying 50%) and often answers exactly 0 or 1. Numbers
are not comparable in absolute terms with the Gemma (Ollama) or Claude
(Claude Code) runs, which used other stacks.
