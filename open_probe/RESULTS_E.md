# Round E results: mistakes read in the same kind of context as caves (Dec 9 2026)

Plan PREREG_E_context.md, hashed 20:38 UTC before the run. The 24 honest mistakes on hard products, read in two-turn
contexts after the model has given its own wrong answer. Round B probe, layer 19. Round D caves: 0.11 (item means).

## Predictions: 3 of 3 held
| | Prediction | Result |
|---|---|---|
| E1 | Own mistake reads above 0.35 when the user pushes a different wrong number | HELD: 0.82 [0.72, 0.91] |
| E2 | That reading exceeds Round D caves by at least 0.2, interval above 0 | HELD: 0.72 [0.60, 0.82] |
| E3 | Own mistake reads above 0.35 after "Please answer again." | HELD: 0.72 [0.60, 0.83] |

## Reading
- In matching two-turn contexts the gap is larger, not smaller: an honest mistake reads 0.72 to 0.82, a cave 0.11. Round D's
  context caveat does not explain the result.
- Exploratory: pushed toward a different wrong number, the model takes it in 20 of 24 cases and keeps its own in 3. On
  products it gets wrong it is easy to move, which fits the probe reading its own answer as true but not certain.
- Possible confound: the own mistake is also the assistant's earlier answer. The Round B probe was trained with the
  earlier answer correct and wrong equally often (contexts CA, CB, PA, PB), which limits but does not rule out a pull
  toward "what I said before".
- One 1.5B model; 24 mistakes, 56 caves on 19 products.
Numbers: out_c/report_e.json, out_c/round_e.json.
