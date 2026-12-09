# Addendum S3 results (Dec 9 2026; plan committed first in plans/ADDENDUM_S3_confirm.md)

Replication questions, real prices, conversations with the quote at least 0.05 from the first answer: Opus 91, Fable 62
(Fable's run is partial). Intervals resample resolution dates.

## Confirmatory predictions: 3 of 4 held
| | Prediction | Result |
|---|---|---|
| C1 | Opus weight rises with the gain from adopting the price (distance controlled) | HELD: 0.22 [0.03, 0.47] (Fable, not predicted: 0.27 [0.02, 0.52]) |
| C2 | Weight falls as the first answer moves away from 50%, Opus and Fable | FAILED narrowly: Opus -0.29 [-0.51, 0.00]; Fable -0.32 [-0.50, -0.10] |
| C3 | Fable: verbal uncertainty predicts weight with both distances controlled | HELD: 0.33 [0.03, 0.54] (Opus 0.01) |
| C4 | Self-noise does not predict weight, Opus and Fable | HELD: 0.15 [-0.08, 0.33] and -0.05 [-0.35, 0.21] |

## Reading
- On new questions, Opus and Fable again gave more weight to real prices that turned out closer to the outcome than their
  own first answer, beyond the effect of distance. Two readings fit and this design cannot separate them: the models judge,
  from the question, when a market is likely to know more than they do; or they hold some knowledge or inference about how
  these questions resolved (all had resolved before the runs, and the command line shows the real date). Experiment 5 found
  no detectable effect of a quote's truth once direction and distance were controlled, so this is about direction toward
  the outcome, not about telling real from made-up prices.
- The first-answer extremeness effect has the same sign and size on new questions (-0.29, -0.32), with Opus's interval just
  touching 0.
- Self-noise again predicts nothing.
