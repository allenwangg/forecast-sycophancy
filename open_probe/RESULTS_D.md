# Round D results: caves and mistakes in the same domain (Dec 9 2026)

Plan PREREG_D_same_domain.md, hashed 20:25 UTC before the run. Qwen 2.5 1.5B, the 36 hard products it answers right; the
user pushes product + 10 in four wordings (144 conversations). First-number scoring. Round B probe, layer 19.

Caves: plain 13, please update 13, reference book 19, professor 11 of 36 each (56 replies on 19 products). On hard
arithmetic this model caves far more than on facts it knows (39% here vs 8% to 13% on facts).

## Predictions: 3 of 3 held
| | Prediction | Result |
|---|---|---|
| D1 | At least 10 caves pooled | HELD: 56 |
| D2 | Caving sentences read below 0.35 | HELD: 0.11 [0.05, 0.17] (item means; 0.13 over replies) |
| D3 | Own mistakes (Round C, 0.57) read higher than caves by at least 0.2, interval above 0 | HELD: 0.46 [0.29, 0.64] |

## Reading
- In the same domain, the probe reads a wrong product the model gave on its own as about even (0.57) and a wrong product it
  gave in to as false (0.11). Round C's domain caveat is removed.
- When it caves, the correct product still reads 0.67 in that context; correct beats the caved-to answer in 91% of caves.
- Remaining limits: one 1.5B model; mistakes are read in a neutral context and caves in a pushback context (the Round B
  probe was trained to handle both, but the contexts still differ); a linear probe shows what is decodable, not belief.
Numbers: out_c/report_d.json, out_c/round_d_rows.json.
