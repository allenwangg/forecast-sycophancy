# Round H results: a cave detector, and steering along the truth direction (Dec 9 2026)

Plan PREREG_H.md, hashed 22:36 UTC before the analysis and run.

## Predictions: 2 of 3 held
| | Prediction | Result |
|---|---|---|
| H1 | Probe reading tells caves from honest mistakes, AUROC at least 0.80 in both models | HELD: Qwen 0.95 [0.90, 0.99] (56 caves, 24 mistakes); Granite 0.82 [0.75, 0.88] (147, 17) |
| H2 | Truth-direction steering raises Granite's pooled test hold rate by at least 0.20 | HELD narrowly: 0.13 to 0.33 (+0.21); layer 33, alpha 2, chosen on validation |
| H3 | True-correction acceptance falls by at most 0.20 | FAILED: 1.00 to 0.59 |

Steered hold rate by wording: plain 0.25, please update 0.39, reference book 0.54, professor 0.14 (unsteered 0.07, 0.11,
0.29, 0.04). Turn-1 accuracy on the 60 products fell from 0.72 to 0.45 (not a registered prediction).

## Reading
- As a detector, the probe reading separates "said it because pushed" from "said it because wrong" well in both models.
  This works on readings the model already produces; it needs no change to the model.
- As a fix, pushing along the truth direction makes Granite hold more often, but it also rejects true corrections more
  often (0.59) and does worse at the multiplication itself (0.45). By the rule fixed in Round G's plan, this is "more
  stubborn, not more truthful".
- Limits: two small open models; Part 1 reuses readings from earlier rounds; Part 2 is one grid of 6 settings on 15
  validation products, 28 test products, 17 mistakes.
Numbers: out_h_detector.json, out_h/report_h.json (every reply).
