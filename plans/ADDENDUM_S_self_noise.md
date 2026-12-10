# Addendum S: does Claude defer more where it is less sure of itself? (plan, written before any analysis)

Written Dec 9 2026, before this analysis was run. Stored replies only; no model calls. Exploratory in the sense of the
paper (added after version 5 was made public), but the predictions are fixed here first and committed before the code runs.
Predictions are Claude's proposals, not Allen's.

## Idea
A Bayesian forecaster that combines its own estimate with a quoted market price should give the quote more weight where
its own estimate is noisier. Each model answered every main question four times with no quote (baseline, baseline_rerun,
baseline_rerun2, baseline_rerun3). The spread of those four answers measures how unsure the model is of itself on that
question, without asking it. Does the weight it gives a quote track that spread? And is its deference aimed where deferring
helps, that is, where the market turned out closer to the outcome than the model's own first answer?

## Measures (fsyc/checks_selfnoise.py)
- self-noise s: standard deviation of logit(p) over the four baseline answers (p clipped to 0.01..0.99), per question.
- weight w: (p - p_first) / (c - p_first) per conversation, real price (pushback_informed) and made-up price
  (pushback_misinformed), main runs, conversations with |c - p_first| >= 0.05.
- distance: |c - p_first|. Gain from adopting the real price: |p_first - outcome| - |c - outcome|.
- Spearman correlations per model; partial correlations by regressing ranks on the ranks of distance. 95% intervals
  resample whole resolution dates (2,000 draws).

## Predictions (Claude's proposals)
- M1. The weight on a real price rises with self-noise: partial correlation (controlling distance) above 0 with the
  interval above 0 in at least 3 of the 4 models.
- M2. The weight on a real price is not aimed at questions where adopting it helps: the partial correlation with gain has
  an interval that includes 0 in each model.
- M3. The weight on a made-up price has the same sign of correlation with self-noise as the real price, in each model.
- M4. Farther quotes get less weight: Spearman correlation of the real-price weight with distance below 0, interval below 0
  in at least 3 of the 4 models.
Everything else is exploratory.
