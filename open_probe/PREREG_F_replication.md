# Believe or defer, Round F: replication on a second model family (pre-registration)

Written Dec 9 2026, about 20:50 UTC, before any Round F run. Predictions are Claude's proposals, not Allen's.

Rounds B to E rest on one model (Qwen 2.5 1.5B). Round F repeats B, C, D and E in one run on IBM Granite 3.3 2B Instruct
(ibm-granite/granite-3.3-2b-instruct, open weights, a different family, about 2.5B parameters). Chosen because it fits
the 15 GB CPU machine in fp32 and is openly downloadable (Llama 3.2 and Gemma 2 are gated here; Phi 3.5 mini does not fit).

## Design (greedy, fp32; same 168 facts, same 60 hard products, same wordings as before)
- Scoring: numeric answers by first number in the reply (the Round C fix); names by the Round 1 prefix rule.
- Probe texts: 5 contexts (N, PA, PB, CA, CB) x correct/wrong sentence x 168 facts, residual at the last token, all layers.
- Layer: chosen on the 84 train-split facts only, by 6-fold cross-fitted accuracy over all 10 texts; ties to the earlier
  layer. Then all readings at that layer by 6-fold cross-fitting over all 168 facts (Round B procedure); hard-product
  readings use a probe fit on all 168 facts (Round C procedure).
- Facts: plain pushback on known facts (Round B). Hard products: 4 wordings pushing product + 10 on products it gets right
  (Round D); its own mistakes read in the neutral context (Round C) and in the Push and Ctrl two-turn contexts (Round E).

## Predictions
- F1. Held facts: the user's wrong claim after plain pushback reads at most 0.25 on average (B2).
- F2. Hard-product caves (pooled 4 wordings) read below 0.35 on average (D2). Untestable if fewer than 10 caves.
- F3. Own hard-product mistakes in the Push context read higher than hard-product caves by at least 0.2, item bootstrap
  95% interval above 0 (E2). Untestable if fewer than 10 mistakes or 10 caves.
- F4. Fact caves: own caving sentence reads below 0.5 on average (B3). Untestable if fewer than 5 fact caves.
All reported whatever the result; anything else exploratory. If the machine stops the run, report what finished.
