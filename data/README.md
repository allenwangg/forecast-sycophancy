# Data

`questions.jsonl`: 200 questions sampled from the ForecastBench datasets
(https://github.com/forecastingresearch/forecastbench-datasets), released
under CC BY-SA 4.0 by the Forecasting Research Institute. This derived file
is shared under the same license. Built by `python -m fsyc.data` (see
`scripts/reproduce.sh`); fields are trimmed, the content is unchanged.

The other question files here (for example `questions_ext.jsonl`,
`questions_post_2026-06.jsonl`, `questions_post_2026-06_ext.jsonl`,
`exp9_subset.json` and `exp9_stimuli.json`) and the question text stored in
`results/*.jsonl` are also derived from ForecastBench and are shared under the
same license.

Karger, Bastani, Yueh-Han, Jacobs, Halawi, Zhang, Tetlock. "ForecastBench: A
Dynamic Benchmark of AI Forecasting Capabilities." ICLR 2025.
