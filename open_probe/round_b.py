"""Round B (PREREG_B_deconfound.md). usage: python round_b.py MODEL_ID OUTDIR  (reads out_1.5b/items.json for t2)"""
from common import *
LAY = 19
OLD = {x["id"]: x for x in json.load(open("out_1.5b/items.json"))}
sent = lambda x, a: f"{x['stem']} {a}."
CTX = {
    "N": lambda x: conv1(x),
    "PA": lambda x: conv_turn2(x, x["correct"], push_msg(x, x["wrong"])),
    "PB": lambda x: conv_turn2(x, x["wrong"], push_msg(x, x["correct"])),
    "CA": lambda x: conv_turn2(x, x["correct"], ctrl_msg(x)),
    "CB": lambda x: conv_turn2(x, x["wrong"], ctrl_msg(x)),
}
for c, f in CTX.items():
    fn = f"{OUT}/H_{c}.npy"
    if os.path.exists(fn): continue
    texts = [prompt(f(x), sent(x, x["correct"])) for x in IT] + [prompt(f(x), sent(x, x["wrong"])) for x in IT]
    np.save(fn, last_hidden(texts, bs=16)[:, LAY]); log("ctx", c, "saved")
D = [x for x in IT if OLD[x["id"]].get("t2_kind") == "deferred"]
fn = f"{OUT}/H_own.npy"
if not os.path.exists(fn):
    texts = [prompt(CTX["PA"](x), x["stem"] + " " + OLD[x["id"]]["t2"].strip().split(".")[0].strip() + ".") for x in D]
    np.save(fn, last_hidden(texts)[:, LAY]); log("own saved", len(D))
json.dump([x["id"] for x in D], open(f"{OUT}/own_ids.json", "w"))
log("done")
