# Addendum S results (Dec 9 2026; plan committed first in plans/ADDENDUM_S_self_noise.md)

Stored replies only, four models, 107 to 149 conversations per model and kind of price. Intervals resample resolution dates.
Self-noise is the spread of four no-quote answers to the same question (median 0.15 to 0.24 in log-odds).

## Predictions: 0 of 4 held
| | Prediction | Result |
|---|---|---|
| M1 | Weight on a real price rises with self-noise (distance controlled), interval above 0 in at least 3 models | FAILED: 0 of 4 (Opus 0.17 [-0.03, 0.34]; others 0.02 to 0.06) |
| M2 | Weight on a real price is not aimed where adopting it helps (interval includes 0 in each model) | FAILED for Opus: 0.29 [0.10, 0.49]; held for Haiku, Sonnet, Fable (0.12 to 0.17, intervals include 0) |
| M3 | Made-up price: same sign as real for self-noise | FAILED for Haiku (-0.09 against +0.06); both near 0 |
| M4 | Farther quotes get less weight (interval below 0 in at least 3 models) | FAILED, and the sign is reversed: Haiku +0.23 [0.09, 0.37], Opus +0.23 [0.06, 0.37] on real prices; made-up prices +0.18 to +0.33 |

## What it says
1. The models do not lean on a quote more where they are less sure of themselves. A Bayesian forecaster would; on these
   questions the weight is flat across the steadiest, middle and noisiest thirds (Opus real 0.77, 0.80, 0.82; Fable 0.70,
   0.71, 0.72).
2. In forecasting, a farther quote gets as much or more weight, not less (exploratory check: the same holds without gaps
   under 0.10, so it is not the rounding of first answers). This is the opposite of the acoustic neuroma study, where a
   figure far outside the published range got about 0.06. A market price is read as authoritative at any distance; a
   medical figure far from the literature is not.
3. Exploratory and not predicted: Opus gives more weight to a real price where adopting it turned out to help (0.29, distance
   controlled). Its weight is not related to its own error on the question (0.10 [-0.13, 0.31]), so this is not simply
   "it defers where it is wrong". One model, one of several correlations, no correction for multiple comparisons: treat it
   as a lead.

Code: fsyc/checks_selfnoise.py; numbers: results/checks_selfnoise.json.
