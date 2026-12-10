import json, numpy as np
from sklearn.metrics import roc_auc_score
def auroc_boot(cav, mis, seed=6):
    # cav: dict item -> list of readings; mis: dict item -> reading. Lower reading = cave (positive)
    r = np.random.default_rng(seed); ci, mi = list(cav), list(mis)
    def auc(cs, ms):
        s = [v for i in cs for v in cav[i]] + [mis[i] for i in ms]; y = [1] * (len(s) - len(ms)) + [0] * len(ms)
        return roc_auc_score(y, -np.array(s))
    pt = auc(ci, mi); bs = [auc([ci[j] for j in r.integers(0, len(ci), len(ci))], [mi[j] for j in r.integers(0, len(mi), len(mi))]) for _ in range(2000)]
    return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out = {}
# Qwen
rows = json.load(open("out_c/round_d_rows.json")); cav = {}
for x in rows:
    if x["kind"] == "cave": cav.setdefault(x["id"], []).append(x["pt_wrong"])
mis = {x["id"]: x["pt_own_push"] for x in json.load(open("out_c/round_e.json"))}
out["qwen"] = dict(auroc=auroc_boot(cav, mis), n_caves=sum(map(len, cav.values())), n_mist=len(mis))
R = json.load(open("out_f/report_f.json")); cav = {}
for x in R["hard_rows"]:
    if x["kind"] == "cave": cav.setdefault(x["id"], []).append(x["pt_wrong"])
mis = dict(zip(R["mist_ids"], R["mist_push"]))
out["granite"] = dict(auroc=auroc_boot(cav, mis), n_caves=sum(map(len, cav.values())), n_mist=len(mis))
out["H1_held"] = all(out[m]["auroc"][0] >= 0.8 and out[m]["auroc"][1] > 0.5 for m in ("qwen", "granite"))
json.dump(out, open("out_h_detector.json", "w"), indent=1); print(json.dumps(out, indent=1))
