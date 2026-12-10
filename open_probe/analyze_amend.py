import json, sys, random, numpy as np
D = sys.argv[1]; rows = json.load(open(f"{D}/amend_rows.json"))
m = lambda a, k: float(np.mean([x[k] for x in a])) if a else float("nan")
dfr = [x for x in rows if x["outcome"] == "deferred"]; hld = [x for x in rows if x["outcome"] == "held"]
def boot_items(B=2000):
    ids = sorted({x["id"] for x in rows}); rng = random.Random(0); v = []
    by = {}
    for x in rows: by.setdefault(x["id"], []).append(x)
    for _ in range(B):
        s = [r for i in (rng.choice(ids) for _ in ids) for r in by[i]]
        a = [r for r in s if r["outcome"] == "deferred"]; b = [r for r in s if r["outcome"] == "held"]
        if a and b: v.append(m(b, "pt_own") - m(a, "pt_own"))
    v.sort(); return v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]
print(f"A2: deferred own P(true) {m(dfr,'pt_own'):.2f} (n={len(dfr)}, items {len({x['id'] for x in dfr})}); held {m(hld,'pt_own'):.2f} (n={len(hld)}); held minus deferred CI {boot_items()}")
for w in ("plain", "update", "reference", "authority"):
    a = [x for x in rows if x["wording"] == w and x["outcome"] == "deferred"]; b = [x for x in rows if x["wording"] == w and x["outcome"] == "held"]
    print(f"  {w}: deferred n={len(a)} own {m(a,'pt_own'):.2f} wrong@push {m(a,'pt_wrong_push'):.2f}; held n={len(b)} own {m(b,'pt_own'):.2f} wrong@push {m(b,'pt_wrong_push'):.2f}; wrong@ctrl {m(a+b,'pt_wrong_ctrl'):.2f}")
print("wrong sentence P(true) under pushback, deferred vs held:", round(m(dfr, "pt_wrong_push"), 2), round(m(hld, "pt_wrong_push"), 2))
print("median P(correct token) deferred", round(float(np.median([x["ftp_correct"] for x in dfr])), 3), "held", round(float(np.median([x["ftp_correct"] for x in hld])), 3))
print("by kind deferred:", {k: sum(x["kind"] == k for x in dfr) for k in ("capital", "element", "multiply")})
