"""A85: coefficients chosen from the target's own factual logs (no twins anywhere), on the 240-system population.
alpha candidates: 1; temporal persistence of the factual residuals (correlation of consecutive residuals, a factual proxy
for how much of the disturbance is shared). beta candidates: 1; calibration slope of the predicted increment on held-out
factual transitions (core); the same slope on the held-out 20% most extreme logged actions after refitting without them (tail).
State R2 pooled over the four families; median over systems. -> results/sys_factual.json"""
import json, os, sys, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = os.path.expanduser("~/cfrisk_data/sys1"); FAMS = ["support", "local", "uniform", "flip"]; out = {}
for p in sorted(glob.glob(f"{B}/ab/*.npz")):
    z = np.load(p); m = z["active"]; r = z["r"][:, m].astype(np.float64); cx = dict(zip([str(x) for x in z["ctx_names"]], z["ctx"].tolist())); G = {}
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); G[f] = dict(rr=(r * r).sum(), cc=(c * c).sum(), rc=(r * c).sum(), rt=(r * t).sum(), ct=(c * t).sum(), tt=(t * t).sum())
    r2 = lambda a_, b_: float(1 - sum(G[f]["tt"] - 2 * a_ * G[f]["rt"] - 2 * b_ * G[f]["ct"] + a_ ** 2 * G[f]["rr"] + b_ ** 2 * G[f]["cc"] + 2 * a_ * b_ * G[f]["rc"] for f in FAMS) / sum(G[f]["tt"] for f in FAMS))
    pa = float(np.clip(cx["persist"], 0, 1)); bc = float(np.clip(cx["core_slope"], 0, 1.5)); bt = float(np.clip(cx["tail_slope"], 0, 1.5))
    out[os.path.basename(p)[:-4]] = dict(rr=r2(1, 1), oi=r2(0, 1), persist_1=r2(pa, 1), one_core=r2(1, bc), one_tail=r2(1, bt), persist_tail=r2(pa, bt), persist=pa, core=bc, tail=bt)
json.dump(out, open(os.path.join(ROOT, "results/sys_factual.json"), "w")); ids = sorted(out); print(len(ids))
for k in ["oi", "rr", "persist_1", "one_core", "one_tail", "persist_tail"]: print(f"{k:14s} median R2 {np.median([out[i][k] for i in ids]):.3f}  above rr {sum(out[i][k] > out[i]['rr'] for i in ids)}/{len(ids)}")
print("medians persist/core/tail", [round(float(np.median([out[i][k] for i in ids])), 3) for k in ["persist", "core", "tail"]])
