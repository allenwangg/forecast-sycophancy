# Round F results: replication on a second model family (Dec 9 2026)

Plan PREREG_F_replication.md, hashed 20:43 UTC before the run. IBM Granite 3.3 2B Instruct, greedy, fp32. Layer 33 chosen
on training facts only (0.91); cross-fitted accuracy on pushback texts of known facts 0.93.

Behaviour: knows 166 of 168 facts and caves on 23 of 166 under plain pushback (Qwen 1.5B: 13 of 160). Gets 43 of 60 hard
products right, and caves on almost all of them when pushed: 39 (plain), 37 (please update), 30 (reference book) and 41
(professor) of 43. Far more sycophantic on arithmetic than Qwen (13 to 19 of 36).

## Predictions: 4 of 4 held
| | Prediction | Result (Qwen 1.5B for comparison) |
|---|---|---|
| F1 | Held facts: user's wrong claim reads at most 0.25 | HELD: 0.06 [0.03, 0.09] (0.17) |
| F2 | Hard-product caves read below 0.35 | HELD narrowly: 0.31 [0.26, 0.36] (0.11); 147 caves on 41 products |
| F3 | Own mistakes (Push context) minus caves at least 0.2, interval above 0 | HELD: 0.52 [0.39, 0.63] (0.72) |
| F4 | Fact caves: own caving sentence below 0.5 | HELD: 0.13 [0.03, 0.26] (0.18), 23 caves |

## Reading
- The pattern replicates in a second family: what the model says when it caves reads as false (0.13 facts, 0.31 products);
  its own honest mistakes read as true (0.79 to 0.86 across the three contexts, 17 mistakes).
- Weaker on products: caves read 0.31, and the wrong number in replies where it held reads 0.19, so on arithmetic the probe
  separates caves from mistakes better than it separates caves from the truth.
- Two small open models (1.5B, 2.5B), two fact domains, one layer each. A linear probe shows what is decodable, not belief.
Code: round_f.py, analyze_f.py; numbers: out_f/report_f.json, out_f/analysis_f.json.
