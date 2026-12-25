"""A12 item 4: evaluate rank-averaged stacks of saved per-query predictions with the meta_dev metric (margin over the
best PROTOCOL_G3 score per held-out task). Usage: python scripts/preds_eval.py --split tune --preds C2 C3 [--w 0.5 0.5]"""
import argparse, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from detect.meta import load, G3_LIST, unit_rank
from cfrisk_synth import auroc, naurc
from provenance import git_info
EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--w", nargs="+", type=float, default=None); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot")
ap.add_argument("--target", default="rr", choices=["rr", "oi"]); ap.add_argument("--log", default="results/meta_dev.jsonl"); a = ap.parse_args()
seeds = range(0, 5) if a.split == "tune" else range(5, 10); w = a.w or [1.0] * len(a.preds)
R = [d for d in load(a.dump) if d["seed"] in seeds and d["task"] in EVAL]; rng = np.random.default_rng(0)
if a.target == "oi":
    for d in R: d["e_rr"] = d["e_oi"]
per = {}
for T in EVAL:
    te = [d for d in R if d["task"] == T]; au, na = {"meta": []}, {"meta": []}
    for d in te:
        s = sum(wi * unit_rank(np.load(f"/var/tmp/cfrisk/preds/{p}_{a.split}/{d['task']}_s{d['seed']}_{d['family']}.npy")) for p, wi in zip(a.preds, w))
        top = d["e_rr"] >= np.quantile(d["e_rr"], 0.8); au["meta"].append(auroc(s, top)); na["meta"].append(naurc(s, d["e_rr"], rng))
        for k in G3_LIST:
            sc = sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"]) if k == "rankavg" else d["X"][:, d["names"].index(k)]
            au.setdefault(k, []).append(auroc(sc, top)); na.setdefault(k, []).append(naurc(sc, d["e_rr"], rng))
    au = {k: float(np.mean(v)) for k, v in au.items()}; na = {k: float(np.mean(v)) for k, v in na.items()}
    b = max(G3_LIST, key=lambda k: au[k])
    per[T] = dict(meta=au["meta"], best=b, margin=au["meta"] - au[b], naurc_meta=na["meta"], naurc_min=min(na[k] for k in G3_LIST))
mar = [p["margin"] for p in per.values()]
summ = dict(mean_margin=float(np.mean(mar)), n_ge_003=int(sum(m >= 0.03 for m in mar)), n_naurc=int(sum(p["naurc_meta"] < p["naurc_min"] for p in per.values())))
print(f"stack {'+'.join(a.preds)} w={w} {a.split}  mean margin {summ['mean_margin']:+.4f}  >=0.03 on {summ['n_ge_003']}/6  nAURC {summ['n_naurc']}/6  | "
      + " ".join(f"{T[:5]} {p['margin']:+.3f}" for T, p in per.items()))
open(os.path.join(ROOT, a.log), "a").write(json.dumps(dict(exp="meta_dev_stack", split=a.split, target=a.target, dump=a.dump, preds=a.preds, w=w, per_task=per, **summ, **git_info())) + "\n")
