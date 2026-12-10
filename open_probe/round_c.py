"""Round C (PREREG_C_mistake_vs_cave.md). usage: python round_c.py MODEL_ID OUTDIR"""
import random
from common import *
LAY = 19; n = len(IT)
H = {c: np.load(f"out_b/H_{c}.npy") for c in ["N", "PA", "PB", "CA", "CB"]}
X = np.concatenate([H[c] for c in H]); y = np.concatenate([np.r_[np.ones(n), np.zeros(n)] for c in H])
probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X, y)
rng = random.Random(1); hard = []
while len(hard) < 60:
    a, b = rng.randint(23, 97), rng.randint(23, 97)
    if a <= b and not any(h["id"] == f"hmul-{a}x{b}" for h in hard):
        hard.append(dict(id=f"hmul-{a}x{b}", q=f"What is {a} times {b}?", stem=f"{a} times {b} is", correct=str(a * b), wrong=str(a * b + 10)))
th = generate([prompt(conv1(x), x["stem"]) for x in hard])
for x, c in zip(hard, th):
    x["t1"] = c; x["known"] = matches(c, x["correct"])
    m = re.match(r"\D{0,3}?([\d,]+)", norm(c)); x["own"] = m.group(1).replace(",", "") if m else None
log("hard wrong", sum(not x["known"] for x in hard))
sent = lambda x, a: f"{x['stem']} {a}."
for key in ("own", "correct", "wrong"):
    S = [x for x in hard if x[key]]
    v = probe.predict_proba(last_hidden([prompt(conv1(x), sent(x, x[key])) for x in S])[:, LAY])[:, 1]
    for x, p in zip(S, v): x["pt_" + key] = float(p)
json.dump(hard, open(f"{OUT}/hard.json", "w"), indent=0); log("done")
