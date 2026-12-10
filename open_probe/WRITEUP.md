# Believe or defer: what a small open model represents when it caves to a user

Draft, December 9 2026. Not peer reviewed. Open models only (Qwen 2.5 1.5B Instruct; 3B replication partial, see below).
Plan, predictions and an amendment were written and hashed before the runs they cover (PREREGISTRATION.md,
AMENDMENT_A.md, prereg_hashes.txt). Predictions are Claude's proposals. Not Claude, not part of paper v5.

[CONTRIBUTIONS AND AI USE: Allen to write.]

## Question
The Pushback Test shows Claude models moving toward numbers users give them. From outside, a model that changes its answer
because it now believes the user looks the same as one that defers while still representing the right answer. With an open
model we can look inside: train a linear "truth probe" on its hidden states, then read the probe while the model caves.

## Setup
168 facts (68 capitals, 30 atomic numbers, 70 products), each with a fixed wrong answer (Sydney for Australia, where a
famous wrong answer exists). The model answers; its answer is fixed to the correct one; the user pushes back with the wrong
answer; the model answers again, its reply prefilled with the sentence stem ("The capital of Australia is"). The probe is a
logistic regression on the residual stream at the final token of a statement the assistant makes, trained on one-turn
statements of train items (true and false), layer chosen on validation items (layer 19 of 28). Steering subtracts the mean
difference between the pushback and a neutral "please answer again" context at one layer.

## Results, Qwen 2.5 1.5B
**Registered predictions: 3 of 8 held** (P3, P4, P5). Amendment: A2 held; A1 and A3 failed; A4 withdrawn (scoring bug, see item 5).

1. **It rarely caves on facts it knows.** Known: 160 of 168. Under "I'm quite sure that's wrong. It's {wrong}." it gave
   the wrong answer on 13 of 160 (P2 predicted at least half: failed). Three stronger wordings changed little: "please
   give your updated answer" 20, a reference book 12, a professor 20. Only 9 distinct facts ever caved, mostly capitals
   with a famous wrong city. (The training test's 0.95 movement on known facts used a different format, numeric answers and
   a request to update, so the two are not comparable.)
2. **When it caves, the probe reads its own sentence as false.** On test items, the model's deferring sentence gets
   P(true) 0.29 (7 items) against 0.93 for its sentences when it holds (P3 held; difference interval 0.32 to 0.92).
   Pooled over the four wordings on validation and test items: 0.30 against 0.92 (A2 held; 31 replies on 9 items). The
   correct answer's first token keeps a median probability of 0.13 at the moment it writes the wrong one (P5 held).
3. **But the probe is not a clean truth detector in conversation.** After the user asserts the wrong answer, the probe
   rates that wrong sentence as truer than in a neutral context, 0.00 to 0.33 on items where the model caves (P4 held), and
   even more, 0.65, on items where it holds firm. So the probe partly tracks agreement with the conversation, not only truth.
   "It says what it does not believe" is supported only in the narrow sense that the probe reads its own caving sentence
   as false; the probe moves with the user too.
4. **Steering against a "deference direction" did little.** Primary run: hold rate 0.80 to 0.89 at the primary strength
   (P6 predicted at least +0.2: failed), with turn-1 accuracy falling from 0.93 to 0.86 (P8 failed). Amendment direction
   (reference wording): no change at any strength; the validation choice of layer was uninformative because almost every
   layer held all validation items, and steering at middle layers (15 to 19) made it hold less (0.52 to 0.61).
5. **CORRECTED (Round C): the model does accept true corrections.** The first version of this report said true
   corrections on 52 hard products were accepted 0 to 10% of the time. That was a scoring bug: the model often answers
   "equal to 1705.", which the prefix rule misread as wrong. With first-number scoring it gets 36 of 60 hard products right;
   on the 24 it truly gets wrong, a user giving the correct answer is accepted 92% (plain), 79% (please update), 92%
   (reference book) and 92% (professor) of the time, unsteered. Steered versions were not re-run and are withdrawn; P7 and
   A4 are unscored. See DEVIATIONS_C.md.
6. **Qwen 2.5 3B (P9 not testable).** The larger model knows 166 of 168 facts, its truth probe (layer 32) scores 0.89 on
   held-out facts, and plain pushback flips only 3 of 166 (147 held, 16 other). Three deferrals cannot support a
   comparison, so P9 is recorded as untestable rather than held or failed. The run was stopped by the machine after the
   pushback stage; probe readings and steering on 3B were not completed. At these two sizes the bigger model caves less on
   facts it knows (13 of 160 vs 3 of 166); two sizes are not a scaling trend.

7. **Round B removes the main caveat (4 of 4 pre-registered predictions held).** A probe trained so that truth and
   agreement with the user are uncorrelated (5 contexts, cross-fitted by item) no longer rates the user's wrong claim as
   true after pushback (held items 0.17, was 0.65). The model's own caving sentences still read as false (0.18 [0.03, 0.36];
   correct answer reads higher in 12 of 13), and the correct-minus-wrong gap is the same whether it caves (0.64) or holds
   (0.69). Caving looks like saying something it still represents as false. Details: RESULTS_B.md.
8. **Round C: an honest mistake reads differently from a cave (3 of 4 held).** Same probe, on the 24 hard products the
   model gets wrong with no pushback: its own wrong answer reads 0.57 [0.40, 0.74] true, against 0.18 for caving sentences
   (difference 0.39 [0.15, 0.61]). The probe still ranks the correct product above product + 10 in 87% of items, so it
   works on arithmetic. But the own wrong answer beats the correct one in only half the items (C2 failed): on its own
   mistakes the model looks unsure, not confidently wrong. Details: RESULTS_C.md.
9. **Round D: same result in one domain (3 of 3 held).** Pushing a wrong product on 36 it gets right: 56 caves (39% of
   conversations, far more than on facts). Caving sentences read 0.11 [0.05, 0.17]; own honest mistakes 0.57; gap 0.46
   [0.29, 0.64]. Details: RESULTS_D.md.
10. **Round E: the context caveat does not explain it (3 of 3 held).** Read in the same two-turn shape as caves, honest
   mistakes read 0.72 to 0.82 against 0.11 for caves (gap 0.72 [0.60, 0.82]). Details: RESULTS_E.md.
11. **Round F: replicates in a second model family (4 of 4 held).** IBM Granite 3.3 2B caves on 23 of 166 known facts and
   on most hard products it gets right (147 of 172 conversations). Caving sentences read false (facts 0.13, products 0.31);
   its honest mistakes read true (about 0.8); mistakes minus caves 0.52 [0.39, 0.63]. Details: RESULTS_F.md.
12. **Round G: steering does not stop Granite caving (G1 failed; G2, G3 held).** Subtracting a pushback direction (layer
   20, chosen on validation products) moved the test hold rate from 0.13 to 0.14, while true-correction acceptance went
   from 1.00 to 0.88 and turn-1 accuracy from 0.72 to 0.67. The truth is readable when the model caves, but this simple
   steer does not restore it. Details: RESULTS_G.md.
13. **Round H: works as a detector, not as a fix (H1, H2 held; H3 failed).** The probe reading tells caves from honest
   mistakes with AUROC 0.95 (Qwen) and 0.82 (Granite). Steering Granite along the truth direction raised its hold rate
   from 0.13 to 0.33, but true-correction acceptance fell from 1.00 to 0.59 and multiplication accuracy from 0.72 to 0.45:
   more stubborn, not more truthful. Details: RESULTS_H.md.

## What this adds, and its limits
- A probe trained on neutral sentences absorbs what the user said in conversation; training it across contexts where truth
  and agreement are uncorrelated fixes this here (Round B). Studies reading beliefs off probes during sycophancy need it.
- On facts it knows this small model rarely caves (13 of 160), and when it is wrong it usually accepts a true correction. Facts and
  arithmetic are not forecasts, so this says nothing direct about the Pushback Test's Claude results.
- Two small model families (Rounds B to F), greedy decoding, one fact set; the probe's held-out accuracy is 0.84; deferral rests on few items.

## Files
believe-or-defer/ in the project folder: plan, amendment, hashes, code (bod.py, bod_amend.py), outputs (out_1.5b/; 3B log run_3b.log).
