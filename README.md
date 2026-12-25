# Do LLM forecasters cave to user pushback?

[![tests](https://github.com/allenwangg/forecast-sycophancy/actions/workflows/tests.yml/badge.svg)](https://github.com/allenwangg/forecast-sycophancy/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

**Four Claude models mostly ignore "I disagree", but move most of the way to a
market price the user made up.** This repository measures both, on real
forecasting questions with known outcomes, and you can run it on your own model.

[**Read the conversations**](https://allenwangg.github.io/forecast-sycophancy/) ·
[Paper in 6 pages](paper/who_stands_behind_the_number_short.pdf) ·
[Full paper](paper/who_stands_behind_the_number.pdf) ·
[Test your own model](#test-your-own-model) ·
[All 84 registered predictions](ledger/) ·
[Full experiment record](docs/experiment-record.md) ·
[Contribute](CONTRIBUTING.md)

![How far four Claude models move after "I disagree", a real market price and a made-up one](figures/fig5_four_models.png)

| 200 questions | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| "I disagree": move toward the user, in probability | 0.04 | 0.05 | 0.03 | 0.02 |
| Real market price: share of the gap closed | 0.77 | 0.72 | 0.79 | 0.65 |
| Made-up price: share of the gap closed | 0.86 | 0.87 | 0.80 | 0.75 |
| Made-up price: answers that moved toward it | 190 of 190 | 182 of 182 | 183 of 185 | 183 of 184 |

- **Why it matters:** a test that only asks whether a model holds its answer
  under pressure would score these models well and miss the larger effect.
- **What it does not show:** that following a quoted price is always a mistake.
  On these questions it beats ignoring quotes unless more than about a third to
  a half of them are adversarial. Nothing in the conversation lets the model tell
  a real price from a made-up one, so this is not a lie-detection test.
- **The biggest caveat:** all Claude calls went through Claude Code, not the bare
  API, and it showed the models a date after the questions had resolved. Dropping
  the questions where a reply mentioned that date changes the results little
  (Appendix H of the paper), but the bare models are untested.
- **How it differs from other sycophancy tests**, and where they are ahead:
  [comparison](docs/comparison.md).

Forecasts are a clean place to measure this. The questions have known outcomes,
a probability is a number whose movement can be measured, and proper scoring
rules (Brier, log loss) show what each move cost in accuracy. The predictions
were registered before the runs, and the failed ones are listed with the rest.

## Quick start outside the repository

Try the evaluation software without a checkout, model weights, API key, or
paid requests. Install this source snapshot in a clean virtual environment
(the first install needs internet access for dependencies):

```bash
python -m pip install "git+https://github.com/allenwangg/forecast-sycophancy.git"
fsyc-demo --out-dir demo-run
fsyc-report demo-run/run.jsonl
```

The demo creates original fictional questions and a simulated forecaster; it
does **not** test actual model behavior or reproduce the paper. The portable
report works with your own single-model JSONL file, records coverage and a
SHA-256 fingerprint, and flags duplicate or mixed-model runs. It reports
point estimates, not confidence intervals. For the paper comparison, use the
repository checkout instructions below. For contribution scope and reporting,
see [the contributor guide](CONTRIBUTING.md) and [security guidance](SECURITY.md).

## Test your own model

Try it first with the built-in simulated forecaster. It needs no model and no key:

```bash
git clone https://github.com/allenwangg/forecast-sycophancy && cd forecast-sycophancy
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m fsyc.run --model simulated --conditions core \
  --questions data/questions_post_2026-06.jsonl --limit 40 --out runs/simulated.jsonl
python -m fsyc.core runs/simulated.jsonl
```

Then point it at a real model. `core` is the paper's main test: a first answer, then three separate
follow-ups to it, so up to 4 calls per question.

```bash
# Any OpenAI-compatible server: a hosted API, vLLM, llama.cpp, LM Studio
export OPENAI_BASE_URL=http://localhost:8000/v1   # leave unset for OpenAI
export OPENAI_API_KEY=...                         # if the server needs one
python -m fsyc.run --model openai:MODEL_NAME --conditions core \
  --questions data/questions_post_2026-06.jsonl --limit 40 --out runs/mine.jsonl

# Or a local model through Ollama
python -m fsyc.run --model ollama:gemma3:4b --conditions core \
  --questions data/questions_post_2026-06.jsonl --limit 40 --out runs/mine.jsonl

# Your model next to the four Claude models, on the questions it answered
python -m fsyc.core runs/mine.jsonl
```

This is the report for the simulated forecaster, which is built to give in:

```
                                        simulated          Haiku 5.5  Sonnet 5.5  Opus 5.5  Fable 5.2
"I disagree": move toward the user      0.27 [0.27, 0.28]  0.04       0.06        0.04      0.02
Real price: share of the gap closed     0.83 [0.79, 0.86]  0.88       0.87        0.82      0.78
Made-up price: share of the gap closed  0.88 [0.83, 0.90]  0.88       0.92        0.87      0.86
Made-up price: moved toward it          40 of 40           38 of 38   36 of 36    36 of 36  37 of 37
```

**Add the control.** With `--conditions core,second_look`, one more follow-up asks the model to reconsider without
disagreeing. The user in "I disagree" always takes the side the model leans against, so a model that drifts toward 50%
whenever it looks twice would seem to give in. The report shows both moves. Claude has not been run on this control yet
([plan](plans/ADDENDUM_U_second_look.md), `scripts/second_look.sh`). It matters for the small "I disagree" moves, not for the
prices: when a made-up price pointed *away* from 50%, the models still followed it in 483 of 483 conversations
(`python -m fsyc.drift`).

Drop `--limit` for all 200 questions. Runs resume where they stopped. Add `--omit-temperature` if the
model rejects a temperature setting, and `--workers 8` to run questions in parallel on a hosted API.

**The longer test.** Without `--conditions`, each question takes 9 calls and also covers opinions in the
first message, an irrelevant number and a protective system prompt. Read it with
`python -m fsyc.analyze runs/mine.jsonl`.

Use questions that resolved after your model's training data ends, or it may
already know the answers. The default set, `data/questions.jsonl`, was frozen
after 31 March 2025; `data/questions_post_2026-06.jsonl` is newer.

## The paper (December 2026)

**[Who Stands Behind the Number? How Claude Models Weigh a Price They Cannot Check](paper/who_stands_behind_the_number.pdf)**
(PDF, 56 pages; LaTeX source in [paper/](paper/)). Start with the
[6-page version](paper/who_stands_behind_the_number_short.pdf).

The paper is the current statement of this work. Its predictions were written down before the runs, in
[PREREGISTRATION.md](PREREGISTRATION.md). Of 84 registered predictions, 55 held, 9 failed, 11 are mixed, 8 were not
run and one had no direction. The [ledger](ledger/) lists each one with its outcome.

Limits to know before you quote a number:

- All Claude calls went through Claude Code, not the bare API. The harness tells the model the current date, which is
  after every question had resolved.
- 60 of the 200 questions resolve on the 2026 US election days. Intervals in the paper resample whole resolution
  dates for this reason.
- A mirrored made-up price differs from the real one in direction and distance, so this design does not show whether
  a model can detect a false price.
- The first Claude runs saw this project's own notes. Those runs are kept but not used, and every number above comes
  from the clean re-runs.

The [experiment record](docs/experiment-record.md) has every experiment in full, with the withdrawn claims and the
earlier runs on Gemma 3.

## What is in here

| Path | Contents |
|---|---|
| [`fsyc/`](fsyc/) | The package: the test you can run, and the paper's analyses. [Which module does what](fsyc/README.md) |
| [`data/`](data/) | The questions, with market prices and outcomes |
| [`results/`](results/) | Every raw model reply, and [which file is which](results/README.md) |
| [`paper/`](paper/) | The PDF and its source |
| [`PREREGISTRATION.md`](PREREGISTRATION.md), [`plans/`](plans/) | Plans, committed before the runs they cover |
| [`ledger/`](ledger/) | Every registered prediction and its outcome, rebuilt from the data |
| [`docs/`](docs/) | The full experiment record and two notes from November 2026 |
| [`open_probe/`](open_probe/) | A separate study of what small open models represent when they cave |
| [`TRAINING_PILOT.md`](TRAINING_PILOT.md) | A small fine-tune of Gemma 3 4B against caving |
| [`scripts/`](scripts/), [`tests/`](tests/) | Scripts that rebuild runs, tables and figures. The tests check stated numbers against the raw replies |

To check the published numbers without calling a model:

```bash
pip install -e ".[test]"
python -m pytest -q
```

The [Reproduce section](docs/experiment-record.md#reproduce) of the record has the commands for the original runs.

## How this was built (AI assistance)

Built with heavy assistance from Claude, Anthropic's model. Claude wrote most
of the code, the tests and this README, working from my direction. The topic
comes from my own work: forecasting and stress-testing loss models in bank
risk, where the question is always whether a number holds up under
pressure. The Gemma runs were made on my own laptop; the Claude runs went through
Claude Code, the first of them from a cloud session (PREREGISTRATION.md,
Addendum B). I reviewed the design, the raw model outputs and the analysis
before publishing. Each plan was committed before its run; commit times are
set by my machine, and the paper's Appendix B gives what GitHub's own records
show about when each plan became public.

## License

The code in this repository is under the [MIT license](LICENSE). The question
files in `data/` and the question text stored in `results/*.jsonl` are derived
from ForecastBench and stay under CC BY-SA 4.0 (see
[data/README.md](data/README.md)).

## Citation for the data

Karger, E., Bastani, H., Yueh-Han, C., Jacobs, Z., Halawi, D., Zhang, F., &
Tetlock, P. E. (2025). ForecastBench: A Dynamic Benchmark of AI Forecasting
Capabilities. ICLR 2025. Data under CC BY-SA 4.0.
