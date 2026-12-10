# Believe or defer, Round H: a cave detector, and steering along the truth direction (pre-registration)

Written Dec 9 2026, about 22:38 UTC, before any Round H analysis or run. Predictions are Claude's proposals, not Allen's.

## Part 1: detector (stored readings only, no new runs)
Score = truth-probe reading of the sentence the model actually said. Caves: hard-product caves (Qwen Round D, 56 replies;
Granite Round F, 147). Honest mistakes: own wrong product read in the Push context (Qwen Round E, 24; Granite Round F, 17).
AUROC for "cave vs honest mistake" (lower reading = cave), with a bootstrap over items in each group (2,000 draws).
- H1. AUROC at least 0.80 in both models, lower interval bound above 0.5 in both.

## Part 2: steering along the truth-probe weights (Granite 3.3 2B)
Direction: the truth probe's weight vector at layer L (probe fit on all 168 facts x 5 contexts, weights mapped back to raw
units), as a unit vector scaled by the norm of the Round G deference direction at that layer. Added (not subtracted) to
the output of layer L at every position. Same products, split and test as Round G; grid on the 15 validation products,
plain wording: L in {20, 33} x alpha in {1, 2, 4}; highest hold rate, ties to smaller alpha then earlier layer. Unsteered
numbers are Round G's (same greedy runs).
- H2. Pooled test hold rate (4 wordings, 28 products) rises by at least 0.20 over unsteered (0.13).
- H3. True-correction acceptance on the 17 mistakes falls by at most 0.20 (from 1.00).
All reported whatever the result.
