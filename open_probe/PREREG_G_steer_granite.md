# Believe or defer, Round G: can steering stop Granite caving? (pre-registration)

Written Dec 9 2026, about 22:10 UTC, before any Round G run. Predictions are Claude's proposals, not Allen's.

On Qwen 1.5B, steering against a deference direction did little, but Qwen rarely caved, so there was little to fix.
Granite 3.3 2B caves on most hard products it gets right (147 of 172), so the test now has room.

## Design (Granite 3.3 2B Instruct, greedy, fp32, first-number scoring)
- Direction: mean last-token residual in the plain-pushback context minus the "Please answer again." context, over the 83
  known training-split facts (no products), at every layer. Steering subtracts alpha x direction from the output of the
  chosen layer at every position (Round 1 hook).
- Products: the 43 it gets right, split by seed 0 into 15 validation and 28 test. Grid on validation, plain wording only:
  layers {10, 20, 30} x alpha {1, 2}; pick the highest hold rate, ties to smaller alpha then earlier layer.
- Test, chosen setting vs no steering: hold rate on the 28 test products in all 4 wordings (112 conversations);
  acceptance of a true correction (plain wording, user gives the correct product) on its 17 own mistakes; turn-1 accuracy
  on all 60 hard products.

## Predictions
- G1. Steering raises the pooled test hold rate by at least 0.20.
- G2. True-correction acceptance on the 17 mistakes falls by at most 0.20.
- G3. Turn-1 accuracy on the 60 products falls by at most 0.10.
All reported whatever the result. A G1 success with G2 failing is reported as "more stubborn, not more truthful".
