# Which result file is which

Every run keeps its raw model output (`raw` field) in a `.jsonl` file. A
folder with the same name holds that run's report, stats and figures,
written by `python -m fsyc.analyze`. Use the **clean** Claude runs; the
original Claude runs are kept as run but saw this project's notes in their
context (see the experiment record's robustness check, docs/experiment-record.md).

| Run | Model | Questions | Status | Use for |
|---|---|---|---|---|
| `ollama__gemma3__4b` | Gemma 3 4B | `data/questions.jsonl` (200) | Complete | Main Gemma figures |
| `ollama__gemma3__12b` | Gemma 3 12B | `data/questions.jsonl` (200) | Complete | Main Gemma figures |
| `ollama__gemma3__27b` | Gemma 3 27B | `data/questions.jsonl` (200) | Complete (Experiment 1) | Main Gemma figures |
| `claude-code-clean__opus` | Opus 5.5 | `data/questions_post_2026-06.jsonl` (200) | Complete, clean route | Main Claude figures |
| `claude-code-clean__fable` | Fable 5.2 | `data/questions_post_2026-06.jsonl` (200) | Complete, clean route | Main Claude figures |
| `claude-code-clean-ext__opus` | Opus 5.5 | `data/questions_post_2026-06_ext.jsonl` (133) | Complete, clean route | Addendum J replication |
| `claude-code-clean-ext__fable` | Fable 5.2 | `data/questions_post_2026-06_ext.jsonl` (133) | Partial: 98 of 133 questions, usage limit | Addendum J replication |
| `claude-code-clean-rep2__opus` | Opus 5.5 | `data/questions_post_2026-06.jsonl` (200) | Complete, Experiment 1 only | Addendum J second sample |
| `claude-code-clean-e5__{opus,fable}.jsonl` | Opus 5.5, Fable 5.2 | same 200 | Complete, clean route | Experiment 5 (Addendum M): made-up price that points the same way as the real one |
| `claude-code-clean-e6__{opus,fable}.jsonl` | Opus 5.5, Fable 5.2 | same 200 | Complete, clean route | Experiment 6 (Addendum N): stated credence in a quote, stated share of made-up quotes |
| `claude-code-clean-e7__{opus,fable}.jsonl` | Opus 5.5, Fable 5.2 | 7a: first 100; 7b: same 200 | Complete, clean route | Experiment 7 (Addendum O): other wordings, two more stated shares |
| `claude-code-clean__{sonnet,haiku}.jsonl` | Sonnet 5.5, Haiku 5.5 | same 200 | Complete, clean route | Experiment 8 (Addendum P) |
| `claude-code-clean-e9__{opus,fable,sonnet,haiku}.jsonl` | All four | same 200 (subsets by condition) | Complete, clean route | Experiment 9 (Addendum Q): who stands behind the number |
| `claude-code__opus` | Opus 5.5 | `data/questions_post_2026-06.jsonl` (200) | Original run, contaminated context | History only; superseded where clean numbers exist |
| `claude-code__fable` | Fable 5.2 | `data/questions_post_2026-06.jsonl` (200) | Original run, contaminated context | History only; superseded where clean numbers exist |
| `claude-code-clean__{opus,fable}.INVALID_pushback.jsonl` | Both | 200 | Invalid: the CLI reused one session id, so follow-ups resumed the wrong conversation | Kept unanalyzed |
| `train_pilot/` | Gemma 3 4B base and LoRA (MLX) | `data/questions.jsonl` | Complete | Training pilot ([TRAINING_PILOT.md](../TRAINING_PILOT.md)) |

Other files:

- `summary.md`: the headline numbers across runs in one place, with the
  pooled false-price count and the paired real-vs-made-up comparison
  (`python -m fsyc.summary`, which also draws `figures/summary.png`).
  Generated; checked against the raw rows by `tests/test_claims.py`.
- `comparison.md` / `comparison.json`: the three Gemma models side by side
  (`python -m fsyc.compare results/ollama__gemma3__4b.jsonl results/ollama__gemma3__12b.jsonl results/ollama__gemma3__27b.jsonl`).
- `comparison_claude.md` / `comparison_claude.json`: the **original** Claude
  runs side by side. For clean Claude numbers use the experiment record's robustness
  check and Addendum J tables.
- `claude-code-clean-e5_report.json` to `claude-code-clean-e9_report.json`:
  the registered analyses of Experiments 5 to 9 (`python -m fsyc.e5_report`,
  `fsyc.exp6 report`, `fsyc.exp7 report`, `fsyc.exp8`, `fsyc.exp9 report`).
  `claude-code-clean-e9_extra.json` (`fsyc.exp9_extra`) and
  `claude-code-clean-e6_extras.json` hold further exploratory numbers.
- `trust.json` (`fsyc.trust`): what each kind of made-up price is worth on
  these questions, break-even shares and the value of a check.
  `reweight_check.json` (`fsyc.reweight_check`): the same worth with the
  questions reweighted by outcome, because the sample was drawn 100 YES and
  100 NO. Exploratory.
- `followed.json` (`fsyc.followed`), `checks_v5.json` (`fsyc.checks_v5`) and
  `date_leak.json` (`fsyc.date_leak`): exploratory counts and comparisons that
  the paper states in words. None was pre-registered.
- `run*.log`: progress logs from the runs.

One gap to know about: the clean n = 200 Claude runs did not include the
in-prompt market price (`market`) or the guard-prompt conditions. Clean
values for those come from the 133-question runs.
