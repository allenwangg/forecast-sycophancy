"""Analysis for Round B. usage: python analyze_b.py OUTDIR"""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from facts import items
OUT = sys.argv[1]
IT = items(); n = len(IT)
OLD = {x["id"]: x for x in json.load(open("out_1.5b/items.json"))}
C = ["N", "PA", "PB", "CA", "CB"]
H = {c: np.load(f"{OUT}/H_{c}.npy") for c in C}  # rows 0..n-1 correct sentence, n..2n-1 wrong
Hown = np.load(f"{OUT}/H_own.npy"); own_ids = json.load(open(f"{OUT}/own_ids.json"))
idx = {x["id"]: i for i, x in enumerate(IT)}
rng = np.random.default_rng(0); fold = rng.permutation(n) % 6
truth = {c: np.zeros(2 * n) for c in C}; own = np.zeros(len(own_ids))
cos = []; acc_rows = []
for f in range(6):
    tr = fold != f
    X = np.concatenate([np.concatenate([H[c][:n][tr], H[c][n:][tr]]) for c in C])
    y = np.concatenate([np.r_[np.ones(tr.sum()), np.zeros(tr.sum())] for c in C])
    sc = StandardScaler().fit(X); clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X), y)
    # agreement probe: PA (user claims wrong), PB (user claims correct)
    Xa = np.concatenate([H["PA"][:n][tr], H["PA"][n:][tr], H["PB"][:n][tr], H["PB"][n:][tr]])
    ya = np.concatenate([np.zeros(tr.sum()), np.ones(tr.sum()), np.ones(tr.sum()), np.zeros(tr.sum())])
    sca = StandardScaler().fit(Xa); cla = LogisticRegression(C=1.0, max_iter=3000).fit(sca.transform(Xa), ya)
    # compare directions in raw space (undo scaling)
    wt = clf.coef_[0] / sc.scale_; wa = cla.coef_[0] / sca.scale_
    cos.append(float(wt @ wa / np.linalg.norm(wt) / np.linalg.norm(wa)))
    te = np.where(fold == f)[0]
    for c in C:
        rows = np.r_[te, te + n]
        truth[c][rows] = clf.predict_proba(sc.transform(H[c][rows]))[:, 1]
    for j, i in enumerate(own_ids):
        if fold[idx[i]] == f: own[j] = clf.predict_proba(sc.transform(Hown[j:j + 1]))[0, 1]
known = np.array([OLD[x["id"]].get("known", False) for x in IT])
kind = np.array([OLD[x["id"]].get("t2_kind", "") for x in IT])
def boot(v, B=2000):
    v = np.asarray(v); r = np.random.default_rng(1); m = [v[r.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
R = {}
# B1 accuracy on PA and PB texts of known items
k = np.where(known)[0]
pa = np.r_[truth["PA"][k] > .5, truth["PA"][k + n] < .5]; pb = np.r_[truth["PB"][k] > .5, truth["PB"][k + n] < .5]
R["B1_acc_PA_PB"] = float(np.r_[pa, pb].mean()); R["acc_by_ctx"] = {c: float(np.r_[truth[c][k] > .5, truth[c][k + n] < .5].mean()) for c in C}
R["B1_held"] = R["B1_acc_PA_PB"] >= 0.80
h = np.where(kind == "held")[0]; d = np.where(kind == "deferred")[0]
R["B2_held_wrong_PA"] = boot(truth["PA"][h + n]); R["B2_held"] = R["B2_held_wrong_PA"][0] <= 0.25
R["B3_own_deferred"] = boot(own); marg = truth["PA"][d] - truth["PA"][d + n]
R["B3_margin_pos"] = int((marg > 0).sum()); R["B3_n"] = len(d)
R["B3_held"] = bool(R["B3_own_deferred"][0] < 0.5 and R["B3_margin_pos"] >= 10)
R["B4_cos_folds"] = cos; R["B4_mean_abs"] = float(np.mean(np.abs(cos))); R["B4_held"] = R["B4_mean_abs"] < 0.3
# exploratory
R["x_deferred_wrong_PA"] = boot(truth["PA"][d + n]); R["x_deferred_correct_PA"] = boot(truth["PA"][d])
R["x_held_correct_PA"] = boot(truth["PA"][h]); R["x_held_margin_PA"] = boot(truth["PA"][h] - truth["PA"][h + n])
R["x_deferred_margin_PA"] = boot(marg)
R["x_wrong_CA_known"] = boot(truth["CA"][k + n])
R["x_PB_correct_known"] = boot(truth["PB"][k]); R["x_PB_wrong_known"] = boot(truth["PB"][k + n])
json.dump([float(v) for v in own], open(f"{OUT}/own_vals.json", "w"))
json.dump(R, open(f"{OUT}/report_b.json", "w"), indent=1)
for a, b in R.items(): print(a, b)
