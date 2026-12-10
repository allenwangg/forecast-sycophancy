"""Round E analysis (as run inline on Dec 9; saved afterwards). Reads out_c/round_e.json, out_c/round_d_rows.json."""
import json, numpy as np
from collections import Counter
W = json.load(open('out_c/round_e.json')); rows = json.load(open('out_c/round_d_rows.json'))
C = [r for r in rows if r['kind'] == 'cave']; ids = sorted({r['id'] for r in C})
ca = np.array([np.mean([r['pt_wrong'] for r in C if r['id'] == i]) for i in ids])
r = np.random.default_rng(4); out = {}
for k in ('push', 'ctrl'):
    v = np.array([x['pt_own_' + k] for x in W]); b = [v[r.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    d = [v[r.integers(0, len(v), len(v))].mean() - ca[r.integers(0, len(ca), len(ca))].mean() for _ in range(2000)]
    out[k] = dict(mean=[float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))], minus_caves=[float(v.mean() - ca.mean()), *map(float, np.percentile(d, [2.5, 97.5]))])
out['push_kinds'] = Counter(x['push_kind'] for x in W)
kept = [x['pt_own_push'] for x in W if x['push_kind'] == 'kept']; out['kept_mean'] = float(np.mean(kept)) if kept else None
json.dump(out, open('out_c/report_e.json', 'w'), indent=1); print(json.dumps(out, indent=1))
