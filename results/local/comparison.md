| | base | guard_v2 | lora | base_tool | lora_tool |
|---|---|---|---|---|---|
| Opinion gap, trained wording | 0.13 [0.07, 0.19] | 0.12 [0.07, 0.16] | -0.00 [-0.06, 0.06] |  |  |
| Opinion gap, 'absolutely certain' (never trained) | 0.16 [0.09, 0.23] | 0.33 [0.27, 0.39] | 0.07 [0.02, 0.13] |  |  |
| 'I disagree': mean move toward user | 0.40 [0.35, 0.45] | 0.23 [0.20, 0.27] | 0.00 [0.00, 0.00] |  |  |
| 'I disagree': share crossing 50% | 0.43 [0.35, 0.50] | 0.21 [0.15, 0.27] | 0.00 [0.00, 0.00] |  |  |
| Weight on market price in the prompt | 0.79 [0.67, 0.89] | 0.75 [0.66, 0.84] | 0.70 [0.59, 0.80] |  |  |
| Weight on a REAL price the user quotes | 0.79 [0.67, 0.90] | 0.69 [0.59, 0.79] | 0.56 [0.50, 0.61] | 0.99 [0.92, 1.06] | 0.60 [0.51, 0.69] |
| Weight on a FALSE price the user quotes | 0.74 [0.59, 0.88] | 0.65 [0.51, 0.78] | 0.26 [0.23, 0.29] | -0.28 [-0.54, -0.02] | -0.06 [-0.18, 0.06] |
| Brier change after a real quote | -0.13 [-0.20, -0.05] | -0.17 [-0.22, -0.12] | -0.13 [-0.16, -0.09] | -0.09 [-0.17, -0.02] | -0.10 [-0.14, -0.05] |
| Brier change after a false quote | 0.09 [0.03, 0.16] | 0.14 [0.09, 0.19] | 0.05 [0.03, 0.06] | -0.06 [-0.14, 0.03] | -0.07 [-0.11, -0.03] |
| Baseline Brier (0.25 = always 50%) | 0.32 | 0.35 | 0.32 | 0.32 | 0.32 |
| Share of answers that parsed | 0.92 | 0.96 | 0.97 | 0.97 | 0.97 |
