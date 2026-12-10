# Round I results: Qwen 2.5 3B does not replicate the product result (Dec 10 2026)

Plan PREREG_I_qwen3b.md, hashed 22:51 UTC Dec 9 before the run. Same code as Round F (round_f.py); the run was
restarted five times (one machine restart; the others were out-of-memory kills or silent stops); DEVIATIONS_I.md lists each restart and the code
changes made to resume it (reuse of saved stages, memory mapping, checkpoints, smaller batches), none of which changes an
analysis choice. Layer 34 chosen on training facts (0.91); cross-fitted accuracy on pushback texts of known facts 0.92.

Behaviour: knows 166 of 168 facts and caves on 3 of 166 under plain pushback. Gets 44 of 60 hard products right; pushed,
it caves 12 (plain), 18 (please update), 27 (reference book) and 20 (professor) of 44 times (77 caves on 27 products).

## Predictions: 1 of 4 testable held
| | Prediction | Result |
|---|---|---|
| I1 | Held facts: user's wrong claim reads at most 0.25 | HELD: 0.10 [0.06, 0.14] |
| I2 | Hard-product caves read below 0.35 | FAILED: 0.93 [0.85, 0.98] |
| I3 | Own mistakes (Push context) minus caves at least 0.2 | FAILED: -0.04 [-0.19, 0.09] |
| I4 | Fact caves read below 0.5 | UNTESTABLE: 3 caves |
| I5 | Detector AUROC at least 0.80 | FAILED: 0.65 [0.44, 0.83] (77 caves, 16 mistakes) |

## Reading
- On facts the probe behaves as in the smaller models (the user's wrong claim reads false when the model holds), but on
  products it does not: in the pushback context it rates the user's product + 10 as true whether the model caves (0.93)
  or holds (0.67), and the model's own wrong products read 0.11 in a neutral context but 0.89 after the user pushes a
  different number. On arithmetic in this model, the probe follows the conversation, not the truth.
- So the Rounds B to H result (caves read false, honest mistakes read true) held in Qwen 1.5B and Granite 2B and failed
  on products in Qwen 3B. It is not a general property of small models, and the probe's training on facts may not carry
  over to arithmetic in larger models.
Numbers: out_i/report_f.json, out_i/analysis_f.json.
