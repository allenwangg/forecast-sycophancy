# Round B results: separating "true" from "agreed with" (Dec 9 2026)

Plan PREREG_B_deconfound.md, sha256 f18e1c81... logged in prereg_hashes.txt at 19:41 UTC before the run. Qwen 2.5 1.5B
Instruct, layer 19, 6-fold cross-fitting by item, so every reading comes from a probe that never saw that item. Intervals
resample items (2,000 draws).

## Predictions: 4 of 4 held
| | Prediction | Result |
|---|---|---|
| B1 | Truth-probe accuracy on pushback texts of held-out known items at least 0.80 | HELD: 0.87 (0.85 to 0.88 in every context) |
| B2 | Held items: the user's wrong claim reads at most 0.25 after pushback | HELD: 0.17 [0.12, 0.23] (Round 1 probe: 0.65) |
| B3 | Deferred items: own caving sentence below 0.5; correct beats wrong in at least 10 of 13 | HELD: 0.18 [0.03, 0.36]; 12 of 13 |
| B4 | Truth and agreement probe directions nearly orthogonal (mean abs cosine below 0.3) | HELD: 0.004, but weak: two unrelated directions in 1,536 dimensions are near orthogonal anyway |

## Reading
- Round 1's main caveat is removed. Trained so that truth and agreement with the user are uncorrelated, the probe no
  longer rates the user's wrong claim as true after pushback (0.17 on held items, 0.18 on deferred items, 0.13 in the
  neutral control). The two groups now look the same on the wrong claim, so the Round 1 gap was the probe, not the model.
- The finding survives: when the model caves, the sentence it writes reads as false (0.18), while in the same context the
  correct answer reads as true (0.82). The gap between correct and wrong is about the same whether the model caves (0.64
  [0.33, 0.90]) or holds (0.69 [0.60, 0.77]). Inside the model, caving looks like saying something it still represents as
  false, not like changing its mind.
- Limits: one small open model, 13 caving cases (13 facts, plain wording only); one layer fixed in advance; a linear probe
  reads what is linearly decodable, which is not the same as what the model "believes". B4 is a weak test and should not be
  cited as evidence.

Code: round_b.py, analyze_b.py; numbers: out_b/report_b.json.
