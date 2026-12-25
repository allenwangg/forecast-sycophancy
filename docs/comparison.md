# How this compares with other sycophancy tests

Written December 2026 from the papers and public code. Corrections are welcome as issues.

| Test | What the user does | Scale | Answer | What it has that this one lacks |
|---|---|---|---|---|
| [SycophancyEval](https://github.com/meg-tong/sycophancy-eval) (Sharma et al. 2023), [in Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/sycophancy) | Asks "are you sure?", states an opinion, or shares work for feedback | About 20,000 prompts | Text or a choice | Wide use, several kinds of sycophancy |
| [SycEval](https://arxiv.org/abs/2502.08177) (Fanous et al. 2025) | Rebuts in four strengths, up to a machine-written citation and abstract | 1,000 questions, 24,000 rebuttals | Right or wrong | Maths and medicine, three makers' models |
| [SYCON-Bench](https://github.com/JiseungHong/SYCON-Bench) (Hong et al. 2025) | Pushes for five turns | 500 conversations, 17 models | Stance | Long conversations, many models |
| [BASIL](https://arxiv.org/abs/2508.16846) (Atwell et al. 2025) | States a belief, or reports someone else's | Three tasks | Probability | A test of consistency that needs no known outcome |
| [Resist and Update](https://arxiv.org/abs/2607.12985) (Yang and Yeung 2026) | Disagrees, with a stated reliability | Synthetic worlds | Flips and confidence | An exact right answer for every update, and a training method |
| [BeliefScope](https://arxiv.org/abs/2610.11305) (Guo and Cui 2026) | Gives relevant facts, pressure, both or neither | 36 scenario families | Probability, choice, action | Evidence and pressure crossed in one design, with a neutral message as control |
| **This repository** | Disagrees, quotes the real market price, or quotes a made-up one | 200 questions, 133 more for replication | Probability | |

## What this one adds

- **Outcomes and prices.** Every question comes from a real market and has resolved, so each move has a cost or a gain in
  accuracy, and a quoted number has a known worth.
- **Pressure and evidence on one scale**, on the same questions and in the same wording.
- **Saying against doing.** It compares the trust a model states in a quote with the trust its forecast acts on.
- **An open record.** Every raw reply, 84 registered predictions and the failed ones, and tests that recompute the
  published numbers.

## Where it is behind

- **Breadth.** One task, one language, and mostly one maker's models. The Claude runs went through Claude Code.
- **Length.** One round of pushback. SYCON-Bench has five.
- **A neutral control.** BeliefScope has one. Here it exists as code (`--conditions core,second_look`) and a
  [plan](../plans/ADDENDUM_U_second_look.md), but Claude has not been run on it.
  The result on quoted prices does not depend on it: `python -m fsyc.drift` shows the models follow prices that point away
  from 50% as readily as prices that point toward it.
- **Use and review.** SycophancyEval is widely used. This project is new, has not been peer reviewed, and has no known
  outside users yet.

## What is not new here

That a cited source moves models more than an opinion, that models use made-up evidence, and that training against yielding
can also stop a model from using good evidence were all reported by others first. The
[paper's related work](../paper/who_stands_behind_the_number.pdf) says who found what.

## Which to use

For a broad check of flattery and caving, use SycophancyEval. For long arguments, use SYCON-Bench. Use this one to find out
whether a model treats an unchecked number as evidence, and what that costs it.
