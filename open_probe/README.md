# Believe or defer: a preliminary probe study on small open models

Appendix "Inside two small open models" of the paper. Not about Claude, not about forecasts: simple facts (capitals,
atomic numbers, products) and two-digit multiplication, on Qwen 2.5 1.5B Instruct and IBM Granite 3.3 2B Instruct, on CPU.

- Plans: PREREGISTRATION.md (Round 1), AMENDMENT_A.md, PREREG_B ... PREREG_I. Each plan's SHA-256 was written to
  prereg_hashes.txt before its run. Those hashes were recorded on the machine that ran the study and were not
  timestamped publicly, so they show that a plan was not edited after it was hashed, not when it was hashed. The
  approximate times typed inside plans C and F ("about 20:15", "about 20:50") are later than their logged hash times
  (20:12, 20:43); the logged times are the ones to use.
- Results: WRITEUP.md (rounds 1 to H in order), RESULTS_B.md ... RESULTS_H.md, out_*/ (JSON). Hidden-state arrays
  (out_b/H_*.npy, out_f/H_*.npy, out_g/dir.npy; about 280 MB) are not committed; round_b.py and round_f.py rebuild them.
- Correction: Amendment A's "true corrections accepted 0 to 10%" was a scoring bug (replies like "equal to 1705." were
  misread). It is withdrawn; see DEVIATIONS_C.md. Corrected figures: 79% to 92%.
- Round I (Qwen 2.5 3B) was registered (PREREG_I_qwen3b.md) and was still running when this folder was committed;
  DEVIATIONS_I.md records two restarts.
- analyze_c.py, analyze_d.py and analyze_e.py were run inline first and saved as files afterwards; each reproduces the
  stored report exactly.

Run order: bod.py, bod_amend.py (Qwen 1.5B, out_1.5b), round_b.py (out_b), round_c.py and round_c2.py (out_c),
round_d.py, round_e.py, then round_f.py (Granite, out_f), round_g.py (out_g), round_h.py (out_h), and the analyze_*.py
scripts. Each script's docstring gives its arguments.
