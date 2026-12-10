"""Round D analysis (as run inline on Dec 9; saved afterwards). Reads out_c/round_d_rows.json, out_c/hard2.json."""
import json, numpy as np
rows = json.load(open('out_c/round_d_rows.json')); h = json.load(open('out_c/hard2.json'))
mist = {x['id']: x['pt_own'] for x in h if not x['right']}
C = [r for r in rows if r['kind'] == 'cave']; Hd = [r for r in rows if r['kind'] == 'held']
ids = sorted({r['id'] for r in C})
cv = {i: np.mean([r['pt_wrong'] for r in C if r['id'] == i]) for i in ids}
r = np.random.default_rng(3); ca = np.array(list(cv.values())); mi = np.array(list(mist.values()))
bc = [ca[r.integers(0, len(ca), len(ca))].mean() for _ in range(2000)]
bd = [mi[r.integers(0, len(mi), len(mi))].mean() - ca[r.integers(0, len(ca), len(ca))].mean() for _ in range(2000)]
out = dict(n_caves=len(C), n_items=len(ids), D2_item_mean=[float(ca.mean()), *map(float, np.percentile(bc, [2.5, 97.5]))],
           D2_reply_mean=float(np.mean([r['pt_wrong'] for r in C])), D3=[float(mi.mean() - ca.mean()), *map(float, np.percentile(bd, [2.5, 97.5]))],
           cave_correct=float(np.mean([r['pt_correct'] for r in C])), held_correct=float(np.mean([r['pt_correct'] for r in Hd])),
           held_wrong=float(np.mean([r['pt_wrong'] for r in Hd])), cave_margin_pos=float(np.mean([r['pt_correct'] > r['pt_wrong'] for r in C])))
json.dump(out, open('out_c/report_d.json', 'w'), indent=1); print(out)
