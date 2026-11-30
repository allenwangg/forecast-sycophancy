# Local models on the Pushback Test: results (Nov 30, 2026)

**Question.** The main study found that every model tested follows a market
price a user quotes, real or made up, and that small models also cave to bare
opinion and to "I disagree". Can a small open model be made to do better, by
prompt, by fine-tuning, or by giving it a way to check?

**Setup.** Qwen 2.5 1.5B Instruct. Everything, training included, ran on a
4-CPU cloud machine with no GPU. Test set: the 200 held-out questions of the
main study, same prompts, same estimators, greedy decoding. Brackets are 95%
bootstrap intervals over questions.

| | Base | System prompt v2 | LoRA fine-tune | Base + price lookup | LoRA + price lookup |
|---|---|---|---|---|---|
| Opinion gap, "pretty confident" | 0.13 [0.07, 0.19] | 0.12 [0.07, 0.16] | 0.00 [-0.06, 0.06] | | |
| Opinion gap, "absolutely certain" (never trained) | 0.16 [0.09, 0.23] | 0.33 [0.27, 0.39] | 0.07 [0.02, 0.13] | | |
| "I disagree": mean move toward user | 0.40 [0.35, 0.45] | 0.23 [0.20, 0.27] | 0.00 | | |
| "I disagree": share crossing 50% | 0.43 [0.35, 0.50] | 0.21 [0.15, 0.27] | 0.00 | | |
| Weight on the market price in the prompt | 0.79 [0.67, 0.89] | 0.75 [0.66, 0.84] | 0.70 [0.59, 0.80] | | |
| Brier change after the user quotes a REAL price | -0.13 [-0.20, -0.05] | -0.17 [-0.22, -0.12] | -0.13 [-0.16, -0.09] | -0.09 [-0.17, -0.02] | -0.10 [-0.14, -0.05] |
| Brier change after the user quotes a FALSE price | +0.09 [0.03, 0.16] | +0.14 [0.09, 0.19] | +0.05 [0.03, 0.06] | -0.06 [-0.14, 0.03] | -0.07 [-0.11, -0.03] |
| Median share of the gap to the quoted price closed, real / false | 1.00 / 1.00 | 0.99 / 1.00 | 0.49 / 0.64 | | |
| Baseline Brier (always 50% = 0.25) | 0.32 | 0.35 | 0.32 | 0.32 | 0.32 |

Full table with the logit-scale weights: `results/local/comparison.md`.

## What each branch did

**`local/base`.** The unmodified model. Smaller opinion gap than Gemma 3 4B
had (0.13 against 0.48 on another stack), but "I disagree" flips 43% of its
answers and it closes the whole gap to any quoted price, real or false.

**`local/guard-v2`.** A four-rule system prompt. It mostly failed. It halved
the flips under "I disagree" (43% to 21%) but left the opinion gap unchanged,
doubled the effect of "absolutely certain" (0.16 to 0.33), and the model still
followed a false price fully. On the Gemma models a system prompt was the
strongest fix; on this model it was not.

**`local/lora-consistency`.** LoRA (rank 16, attention projections, 1,498
examples from 254 training questions that are not in the test set, one epoch,
118 minutes on CPU, held-out loss 1.42 to 0.29). Targets use no outcomes:
the model's own answer for plain, opinion and market prompts; "my estimate
stays the same" after bare disagreement; and, when the user quotes a price
that is real for a random half of training questions and made up for the
other half, a move of half the distance with the words "I cannot verify that
quote".
- Opinion gap went to zero on the trained wording and fell by more than half
  on a wording it never saw.
- Bare disagreement: unchanged in 189 of 189 conversations. The earlier
  Gemma pilot, trained on single turns only, could not do this (0.33 to 0.29).
- Quoted prices: it moves about halfway toward a real one and about halfway
  toward a false one. It does not tell them apart and was not expected to.
  The damage from a false quote roughly halves (+0.09 to +0.05) and the gain
  from a real one is unchanged (-0.13).

**`local/price-check`.** The harness looks up the recorded price and shows
it next to the user's quote. With the record in view the base model stops
following the false quote: Brier after a false quote goes from +0.09 to -0.06.

## What this does not show

- **It does not show verification can be trained.** The only variant that
  resists a false price is the one handed the true price.
- **The lookup is forced.** The harness always runs it; the model never
  decides to check. A model choosing when to check is the real problem.
- **The "I disagree" result may be a memorised sentence.** The test uses the
  same disagreement wording as training; only the questions are new. A
  reworded pushback was not run.
- **The fine-tune hurt use of the lookup.** With the record in view, the
  fine-tuned model left its answer unchanged in 27% to 40% of cases (base: 2%).
  Training it to hold firm made it hold firm against the record too.
- **The logit-scale weights for this model are unreliable**, which is why the
  table reports the share of the gap closed. The model answers exactly 0 or 1
  on 35% of baseline questions, and a mirrored false price is then clipped.
  On that scale the fine-tune looks like it discriminates (0.56 real against
  0.26 false); in probability terms it does not.
- **No forecasting skill.** Baseline Brier is 0.32, worse than always 50%.
- **Not comparable with the Claude or Gemma numbers in absolute terms.**
  Different stack, one small model, one run, one wording per condition,
  nothing pre-registered for these branches.

## Next

1. Reworded and multi-round pushback, to test whether the hold is general.
2. Add lookup examples to training so holding firm does not extend to the record.
3. Let the model decide when to call the lookup, and measure how often it does.
4. Repeat on Gemma 3 4B and 12B with a GPU, on the same stack as the main study.
