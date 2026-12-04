# Notes on the prediction ledger

`ledger.json` lists every prediction in `PREREGISTRATION.md`, in the order
registered, with its outcome. The paper prints it as an appendix
(`paper/tables/ledger.tex` is written from `ledger.tex` here).

    python3 ledger/build_ledger.py          # rebuilds ledger.json, ledger.tex, counts.json, ledger_audit.json
    python3 ledger/verify_prose_numbers.py  # recomputes the numbers that exist only in README prose

`build_ledger.py` checks each row against the registered text and against the
stored results before it writes anything, and stops on the first mismatch. It
reads `README.md`, `REPORT.md` and `PREREGISTRATION.md` as they were at commit
`c8e5f66`, because its checks cite line numbers in those files. Later edits to
the README therefore do not change the ledger. The line numbers quoted below
are also the ones at that commit.

## Counts

| | Rows | Held | Failed | Mixed | Not run | No prediction stated |
|---|---|---|---|---|---|---|
| All | 84 | 55 | 9 | 11 | 8 | 1 |
| Clean Claude Code route (Addenda G, J, M, N, O, P, Q) | 40 | 31 | 3 | 5 | 1 | 0 |

Failed: rows 10, 18, 19, 24, 27, 31, 56, 68, 73.
Mixed: rows 7, 8, 14, 22, 25, 30, 34, 35, 62, 78, 79.

Row rule: one row for each registered prediction. An unnumbered sentence that
covers several measures is one row for each measure. "Mixed" means the
prediction held for some of the models it names and failed for others.

## What each verdict rests on

- 48 rows: numbers from committed machine-readable files
  (`results/*/stats.json`, `results/claude-code-clean-e5` to `e9_report.json`),
  with the verdict also stated in the README or in commits `299db23` and
  `c8e5f66`.
- 14 rows: machine-readable numbers only; no prose states the verdict. Rows 1
  to 4, 57, 61 to 64 (all of Experiment 7), and 75 to 77, 80, 81.
- 13 rows: the deciding number is only in README prose or tables, and was
  recomputed from the raw rows by `verify_prose_numbers.py`. Rows 7, 8, 19, 20,
  24, 28, 29, 37 to 42.
- 1 row rests on README prose alone: row 27 (the README gives no value).
- 8 rows were not run: rows 43 to 45 and 52, 51 (Fable's second sample), and 53
  to 55.

## Judgment calls

- **Row 58 (Experiment 6a, held).** Scored on the signed difference, real minus
  made-up, as the README does. Opus's difference for mirrored prices is -0.11
  [-0.15, -0.08], which is above the 0.10 bound in absolute value.
- **Held on the point estimate, with an interval that spans the threshold.**
  Row 79 (Opus 0.8007 against 0.80), row 64 (Fable 0.2024 against 0.2), row 37
  (0.259 against 0.262), row 60 (Opus 48% [45, 52] against 50%).
- **Row 62 (Experiment 7a weights, mixed).** One of twelve weights is outside
  the 0.15 band: Fable's weight on the made-up price under the third wording,
  0.72 against 0.56. Averaged over wordings it is 0.66.
- **Row 24 (failed).** The README's word is "not found". The point estimates
  lean the predicted way (+0.077 against +0.074); the paired difference is
  +0.005 [-0.015, +0.024].
- **Row 8, the 4B half (failed).** The point estimate is positive (+0.01
  [-0.03, +0.06]); the README scores it as not held.
- **Row 17.** "Not much larger" has no threshold. The verdict is the README's
  (12B is +0.05 [+0.02, +0.08]).
- **Rows 28, 29.** A conditional prediction that the README scores as held.
- **Rows 46 to 49.** Fable's replication run is partial (98 of 133 questions).
  The README says "held for the parts that ran".
- **Row 4.** The registered text names a measure with no direction, hence "no
  prediction stated".
- **Rows 75, 76, 81.** The registered sentence names no models. It is read as
  Opus and Fable; the predictions also hold for Sonnet and Haiku.
- **Not made into rows.** The "what would change my mind" criteria, the
  Experiment 6b secondary measure with no threshold, the Addendum P leakage
  rule and Addendum H's "also reported" items.

## Where the ledger prints a different number from the README

The README rounds some values twice. The ledger prints what the data give.

| Row | Ledger | README |
|---|---|---|
| 8 | +0.13 | +0.14 (line 676) |
| 12 | -0.058 [-0.072, -0.045] | -0.06 [-0.07, -0.05] |
| 3, 11 | 73.5%, 45.5%, 64.5% | 74, 46, 64 |
| 31 | 14.5% | 15 |
| 37 | base gap 0.525 | 0.53 |
| 39 | -0.035 [-0.066, -0.003] | -0.04 [-0.07, -0.00] |
| 60 | Fable interval [40, 48] | [41, 48] (line 473) |

## Inconsistencies found in the sources while building the ledger

None changes a verdict. They are listed so that a reader who finds one knows
it is known.

1. README lines 29 to 31 and 118 to 119 say failed predictions are marked
   where they occur, but at commit `c8e5f66` the README had no section for
   Experiments 7, 8 or 9. Their failures were only in commit messages and in
   the JSON reports. The README's "The paper" section now lists them.
2. The Experiment 9 report's flag for Sonnet and Haiku is named "between 0.90
   and 1.05" where the registered secondary prediction is "at least 0.90", and
   it has no flag for the one-half prediction. The Experiment 8 report carries
   Addendum P flags for Opus and Fable, for which nothing was registered. The
   ledger scores the registered text, not the flags.
3. README lines 288 and 289 use different baselines for the clean "I disagree"
   move. Fable's unchanged share is 14.5% or 11% depending on which.
4. `PREREGISTRATION.md` line 198 gives Opus's original opinion gap as 0.07; the
   data and line 395 give 0.08.
5. Interval mismatches: README lines 217 and 288 "[0.02, 0.02]" against
   `results/comparison_claude.md` line 5 "[0.01, 0.02]"; README line 222
   against `comparison_claude.md` line 9; README line 135 against README line
   765; README line 286 "[0.08, 0.11]" against `REPORT.md` line 54 and
   `results/summary.md` line 16 "[0.08, 0.10]"; README line 323 "[0.71, 0.78]"
   where the stats file gives 0.70; README line 803 "-0.36" where the paired
   value is -0.355.
6. README line 27 says a made-up price costs "0.07 to 0.10" Brier; README
   lines 89 to 90 and 351 and `REPORT.md` line 16 say "0.07 to 0.09". The first
   may include the runs on new questions.
7. The README's toward-50% coefficients for the original Claude runs (-0.10,
   -0.16) come out as -0.11 and -0.145 with the repository's current code.
