"""A90b (review W1) on the ManiSkill population: the variants of scripts/sys_w1.py with sources = Meta-World (mw->ms),
other ManiSkill tasks (ms_task), or both (both->ms_task). -> results/sys_w1_ms.jsonl"""
import json, os, sys, glob
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_w1.py")).read(); exec(src_[:src_.index("tk = sorted(")])
mw = list(ids); SPM = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/systems_ms.json")))}
for p in sorted(glob.glob(os.path.expanduser("~/cfrisk_data/sysms/ab/*.npz"))): ALL[os.path.basename(p)[:-4]] = load(p)
ms = sorted(i for i in ALL if i.startswith("ms")); R = []
def run(name, src, tgt):
    F = fit_all(src)
    for i in tgt: r = dict(exp="sys_w1_ms", setting=name, sys=i, task=SPM[i]["task"], b_src=F[3], **one(i, F)); R.append(r); open(os.path.join(ROOT, "results/sys_w1_ms.jsonl"), "a").write(json.dumps(r) + "\n")
run("mw->ms", mw, ms)
for t in sorted({SPM[i]["task"] for i in ms}):
    tg = [i for i in ms if SPM[i]["task"] == t]; rest = [i for i in ms if SPM[i]["task"] != t]; run("ms_task", rest, tg); run("both->ms_task", mw + rest, tg)
K = ["oi", "rr", "a1_b0", "a1_b025", "a1_b05", "a1_bsrc", "a1_blearn", "alearn_b1", "gconst", "full", "a1_boracle", "oracle"]
for st in ("mw->ms", "ms_task", "both->ms_task"):
    Q = [r for r in R if r["setting"] == st]; print(st, len(Q))
    for k in K: d = np.array([r["full"] - r[k] for r in Q]); print(f"  {k:11s} median R2 {np.median([r[k] for r in Q]):.3f}  full better on {int((d > 0).sum())}/{len(Q)}  median(full - this) {np.median(d):+.3f}", flush=True)
