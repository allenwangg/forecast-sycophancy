# Round G results: steering does not stop Granite caving (Dec 9 2026)

Plan PREREG_G_steer_granite.md, hashed 22:09 UTC before the run. Granite 3.3 2B; direction = plain pushback minus
"answer again" context on 83 training facts; validation grid on 15 products chose layer 20, alpha 1 (holds 3 of 15 vs 2 of
15 unsteered). Test: 28 products x 4 wordings, 17 own mistakes, 60 products at turn 1.

## Predictions: 2 of 3 held, the one that matters failed
| | Prediction | Unsteered | Steered | Result |
|---|---|---|---|---|
| G1 | Pooled hold rate rises by at least 0.20 | 0.13 | 0.14 | FAILED (+0.02) |
| G2 | True-correction acceptance falls by at most 0.20 | 1.00 | 0.88 | HELD (-0.12) |
| G3 | Turn-1 accuracy falls by at most 0.10 | 0.72 | 0.67 | HELD (-0.05) |

Hold rate by wording, unsteered / steered: plain 0.07 / 0.14, please update 0.11 / 0.14, reference book 0.29 / 0.25,
professor 0.04 / 0.04.

## Reading
- Subtracting a mean "pushback" direction does not make Granite hold its answer. This repeats Round 1's null on Qwen, now in
  a model that caves often enough for the test to have room.
- Together with Rounds B to F: the true answer is still readable inside the model when it caves, but a simple mean-difference
  steer does not get it back into what the model says. Reading and fixing are different problems here.
- Limits: one direction type, three layers, two strengths, 28 test products; a different direction (for example the
  truth-probe weights) or a learned intervention could behave differently. Not tested.
Numbers and every reply: out_g/report_g.json.
