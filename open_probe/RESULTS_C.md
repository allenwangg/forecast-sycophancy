# Round C results: an honest mistake versus a cave (Dec 9 2026)

Plan PREREG_C_mistake_vs_cave.md, hashed 20:12 UTC before the run. Deviations (a scoring fix made after seeing the first
output, and a correction to Amendment A): DEVIATIONS_C.md. Qwen 2.5 1.5B Instruct, Round B truth probe refit on all 168
facts, layer 19, neutral one-turn context. 60 two-digit products; with first-number scoring the model gets 36 right, 24 wrong.

## Predictions: 3 of 4 held
| | Prediction | Result |
|---|---|---|
| C0 | Probe ranks correct product above product + 10 in at least 65% of items | HELD: 87% |
| C1 | Own wrong answers read above 0.5 on average | HELD narrowly: 0.57 [0.40, 0.74] |
| C2 | Own wrong answer reads higher than the correct product in at least 60% of wrong items | FAILED: 50% |
| C3 | Own wrong answers read higher than caving sentences by at least 0.3, interval above 0 | HELD: 0.39 [0.15, 0.61] |

## Reading
- The probe treats the two kinds of wrong sentence differently: a wrong answer the model produced on its own reads about
  even (0.57), a wrong answer it gave in to reads false (0.18). That is the separation a sycophancy detector would need, in
  this model and setting.
- On its own mistakes the model is not confidently wrong: the correct product reads 0.61 on the same items and wins half
  the time. Consistent with that, it accepts a true correction 79% to 92% of the time (corrected Amendment A test).
- Limits: one 1.5B model; 24 mistakes, 13 caves, on different kinds of fact (arithmetic vs capitals, elements, easy
  products), so part of the gap could be the domain; neutral vs pushback context also differ.

## Correction to earlier results
Amendment A's "true corrections accepted 0 to 10%" was a scoring bug and is withdrawn; corrected figures 79% to 92%
(unsteered). Code: round_c.py, round_c2.py; numbers: out_c/report_c.json, out_c/accept_true_fixed.json.
