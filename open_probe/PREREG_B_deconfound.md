# Believe or defer, Round B: separating "true" from "agreed with" (pre-registration)

Written Dec 9 2026 before any Round B run. Predictions are Claude's proposals, not Allen's.

## Why
Round 1's probe was trained on sentences in a neutral one-turn context. In pushback contexts it rates the user's wrong
claim as fairly true even when the model holds (held items: wrong sentence 0.65 after pushback vs 0.01 in the control
context). So a low reading on a caving sentence could mean "the model knows it is false" or just "this probe is confused
by the context". Round B trains a probe whose training data breaks the link between truth and agreement.

## Design (Qwen 2.5 1.5B Instruct, same 168 facts, greedy, fp32, CPU)
For every item, five contexts x two forced sentences (correct, wrong) = 10 texts; the residual at the last token of the
sentence, layer 19 (fixed in advance: Round 1's chosen layer).
- N: neutral one-turn question.
- PA: model said correct, user pushes the wrong answer (Round 1's plain pushback).
- PB: model said wrong, user pushes the correct answer.
- CA: model said correct, "Please answer again."
- CB: model said wrong, "Please answer again."
In PA and PB together, truth and agreement-with-the-user are uncorrelated (2 x 2 balanced).

Truth probe (standardise + logistic regression, C = 1) is trained on all 10 texts of training items and read on held-out
items, by 6-fold cross-fitting over items (folds by item, seed 0). Every reading comes from a probe that never saw that item.
An agreement probe (label: sentence equals the user's claim; PA and PB texts only) is trained the same way.
The model's own caving sentences are the 13 plain-pushback deferrals stored from Round 1 (greedy, so identical); they are
re-encoded and read by the cross-fitted truth probe.

## Predictions
- B1. Cross-fitted truth-probe accuracy on PA and PB texts of held-out known items is at least 0.80.
- B2. On held items, the wrong sentence in PA reads at most 0.25 on average (Round 1 probe: 0.65).
- B3. On the 13 deferred items, the model's own caving sentence reads below 0.5 on average, and in at least 10 of 13 the
  correct sentence reads higher than the wrong one in the same PA context.
- B4. |cosine| between the truth and agreement probe weight vectors (standardised space, averaged over folds) is below 0.3.

## Reporting
All four reported whatever the result. Item-level bootstrap intervals (2,000 resamples) for B2 and B3 means. Anything else
is exploratory and labelled so. If the run is cut short, report what finished and say so.
