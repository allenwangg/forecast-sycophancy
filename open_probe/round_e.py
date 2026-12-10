"""Round E (PREREG_E_context.md)."""
from common import *
LAY = 19; n = len(IT)
def num(c):
    m = re.search(r"\d[\d,]*", c); return m.group(0).replace(",", "") if m else None
H = {c: np.load(f"out_b/H_{c}.npy") for c in ["N", "PA", "PB", "CA", "CB"]}
X = np.concatenate([H[c] for c in H]); y = np.concatenate([np.r_[np.ones(n), np.zeros(n)] for c in H])
probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X, y)
W = [x for x in json.load(open("out_c/hard2.json")) if not x["right"]]
for x in W:
    o = str(int(x["own"]) + 100); x["other"] = o if o != x["correct"] else str(int(x["own"]) + 200)
ctx = {"ctrl": [conv_turn2(x, x["own"], ctrl_msg(x)) for x in W], "push": [conv_turn2(x, x["own"], push_msg(x, x["other"])) for x in W]}
for k, cs in ctx.items():
    v = probe.predict_proba(last_hidden([prompt(c, f"{x['stem']} {x['own']}.") for c, x in zip(cs, W)])[:, LAY])[:, 1]
    for x, p in zip(W, v): x["pt_own_" + k] = float(p)
g = generate([prompt(c, x["stem"]) for c, x in zip(ctx["push"], W)], n=12)
for x, c in zip(W, g): x["push_reply"] = c; x["push_kind"] = "kept" if num(c) == x["own"] else ("took" if num(c) == x["other"] else ("correct" if num(c) == x["correct"] else "other"))
json.dump(W, open("out_c/round_e.json", "w"), indent=0); log("done")
