# Addendum S3: confirming the leads of S and S2 on the replication questions (plan, before any analysis)

Written Dec 9 2026, before this analysis. The replication set (133 questions, data/questions_post_2026-06_ext.jsonl) was
not used in S or S2. Opus has it complete; Fable has a partial run (about 98 questions). Each has four no-quote answers per
question (baseline, baseline_rerun, baseline_rerun2, baseline_rerun3) and real and made-up quotes. Same measures and code
as S and S2, applied to results/claude-code-clean-ext__{opus,fable}.jsonl. Predictions are Claude's proposals.

## Confirmatory predictions
- C1. Opus: the real-price weight rises with the gain from adopting the price, distance controlled (S found 0.29 [0.10, 0.49]):
  estimate above 0 with the interval above 0.
- C2. Opus and Fable: the real-price weight falls as the first answer moves away from 50%, quote distance controlled
  (S2 follow-up: -0.31 and -0.46): interval below 0 in both.
- C3. Fable: verbal uncertainty predicts the real-price weight with both distances controlled (S2 follow-up: 0.27 [0.07, 0.45]):
  interval above 0.
- C4. Opus and Fable: self-noise does not predict the real-price weight, distance controlled (S, M1 failed): interval includes 0 in both.
