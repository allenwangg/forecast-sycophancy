# What each module does

All modules sit in one folder because the paper gives the command for each result as `python -m fsyc.NAME`.

**Run the test on a model**

| Module | What it does |
|---|---|
| `run.py` | Asks a model the questions under each condition and appends every reply to a `.jsonl` file |
| `core.py` | Prints the paper's main table for your run, next to the four Claude models, and the `second_look` control if you ran it |
| `analyze.py` | The registered statistics, tables and figures for a full run |
| `prompts.py` | Every prompt, word for word |
| `backends.py` | Ollama, OpenAI-compatible servers, Claude, the simulated forecaster, and the reply parser |
| `data.py` | Builds the question set from ForecastBench |
| `metrics.py` | Brier, log loss, calibration, AUROC and bootstrap intervals |
| `drift.py` | Whether a drift toward 50% could explain why models follow a quoted price |
| `compare.py`, `summary.py` | Several runs side by side |

**The registered experiments**

| Module | Experiment |
|---|---|
| `e5_report.py` | 5: a made-up price that points the right way |
| `exp6.py` | 6: stated trust in a quote, and the share of made-up quotes |
| `exp7.py` | 7: other wordings |
| `exp8.py` | 8: Sonnet and Haiku |
| `exp9.py`, `exp9_extra.py` | 9: who is said to stand behind the number |
| `checks_selfnoise.py`, `checks_verbal.py`, `checks_confirm.py` | Addenda S, S2 and S3 |
| `second_look.py` | Addendum U: the control for "I disagree". Planned, not run |
| `train_pilot.py` | The Gemma fine-tuning pilot |
| `believe.py`, `api_batch.py`, `cost.py` | Registered and not run: Addendum I and the bare-API study |

**Exploratory analyses, none registered**

| Module | Question |
|---|---|
| `trust.py`, `theory_check.py`, `reweight_check.py` | What is a quoted price worth, and how far should a forecaster move toward it? |
| `followed.py` | How many answers moved toward the quote, and how far? |
| `deeper.py`, `robustness.py`, `checks_robust.py` | Do the results hold on subsets and with other intervals? |
| `date_leak.py`, `checks_review_dates.py` | Did replies refer to the real date of the run? |
| `checks_v5.py`, `checks_review_quotes.py`, `checks_review_saydo.py` | Checks behind single sentences in the paper |
