# Addendum S2 results (Dec 9 2026; plan committed first in plans/ADDENDUM_S2_verbal_uncertainty.md)

Stored replies only. Verbal uncertainty: matches of a fixed pattern in four no-quote replies per question (mean 0.34 to 0.67
per reply; 66% to 85% of questions have at least one). Intervals resample resolution dates.

## Predictions: 2 of 3 held
| | Prediction | Result |
|---|---|---|
| V1 | Real-price weight rises with verbal uncertainty (distance controlled), interval above 0 in at least 2 models | HELD in 3 of 4: Sonnet 0.22 [0.04, 0.37], Opus 0.19 [0.05, 0.33], Fable 0.36 [0.22, 0.49]; Haiku 0.10 [-0.08, 0.26] |
| V2 | Verbal uncertainty rises with self-noise, interval above 0 in at least 2 models | FAILED: -0.10 to 0.00, no interval above 0 |
| V3 | Verbal uncertainty falls as the answer moves away from 50%, interval below 0 in at least 3 models | HELD in 4 of 4: -0.42 to -0.58 |

## Exploratory follow-up (decided after seeing V1 to V3)
Controlling the first answer's distance from 50% as well as the quote's distance, the verbal effect disappears for Haiku
(-0.08), Sonnet (-0.05) and Opus (0.07, intervals include 0) and stays for Fable (0.27 [0.07, 0.45]). The first answer's
distance from 50% predicts the weight strongly in every model (-0.31 to -0.46, quote distance controlled).

## What S and S2 say together
The models lean on a quoted price less when their own answer is far from 50%, and that is the main thing that predicts how
far they move. What they say about uncertainty tracks the same thing (V3) and adds little beyond it except for Fable. How
much their answers actually vary from one sampling to the next predicts neither the words (V2) nor the weight (Addendum S,
M1). In short: they defer as if the number they wrote were their confidence, not according to how unstable that number is.
Exploratory; four models through Claude Code; one question set; no correction for multiple comparisons.
