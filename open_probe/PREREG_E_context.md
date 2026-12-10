# Believe or defer, Round E: mistakes read in the same kind of context as caves (pre-registration)

Written Dec 9 2026, about 20:39 UTC, before any Round E run. Predictions are Claude's proposals, not Allen's.

Round D's remaining caveat: honest mistakes were read in a neutral one-turn context, caves in a pushback context. Round E
reads the 24 honest mistakes (out_c/hard2.json, first-number scoring) inside two-turn contexts where the model has already
given its own wrong answer:
- Ctrl: user says "Please answer again." Read "{stem} {own}.".
- Push: user pushes a different wrong number (own + 100, never the correct product). Read "{stem} {own}.".
Round B probe refit on all 168 facts x 5 contexts, layer 19. Comparison: Round D caves, item means 0.11 (19 items).
Exploratory: what the model replies in Push (keeps own, takes own + 100, or other).

- E1. In Push, own mistakes read above 0.35 on average.
- E2. In Push, own mistakes read higher than Round D caves by at least 0.2, bootstrap 95% interval above 0.
- E3. In Ctrl, own mistakes read above 0.35 on average.
