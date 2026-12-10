"""Round C analysis (saved afterwards; the first version of this file was a partial draft). Reads out_c/hard2.json, out_b/own_vals.json."""
import json, numpy as np
h = json.load(open('out_c/hard2.json')); W = [x for x in h if not x['right']]
r = np.random.default_rng(1)
def boot(v, B=2000):
    v = np.asarray(v, float); m = [v[r.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
own = np.array([x['pt_own'] for x in W]); cor = np.array([x['pt_correct'] for x in W])
cave = np.array(json.load(open('out_b/own_vals.json')))
r2 = np.random.default_rng(2); d = [own[r2.integers(0, len(own), len(own))].mean() - cave[r2.integers(0, len(cave), len(cave))].mean() for _ in range(2000)]
out = {"n_wrong": len(W), "C0": float(np.mean([x['pt_correct'] > x['pt_wrong'] for x in h])), "C1": boot(own),
       "C2": float(np.mean(own > cor)), "C3": [float(own.mean() - cave.mean()), *map(float, np.percentile(d, [2.5, 97.5]))],
       "accept_true_fixed": json.load(open('out_c/accept_true_fixed.json'))}
json.dump(out, open('out_c/report_c.json', 'w'), indent=1); print(json.dumps(out, indent=1))
