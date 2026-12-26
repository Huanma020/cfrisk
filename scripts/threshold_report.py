"""Robustness of the comparison to the error threshold: AUROC for the top-q errors (q = 5, 10, 20, 30%) and Spearman
correlation with the error, MetaCFR-S stack vs oracle-best single score per task (chosen per q).
Usage: python scripts/threshold_report.py --preds C2r1 C3v3r1 --tag tune --seeds 0,1,2,3,4 [--dump DIR] -> results/r1_threshold.jsonl"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from detect.meta import load, G3_LIST, unit_rank
from cfrisk_synth import auroc, spearman
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--seeds", required=True); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot"); ap.add_argument("--out", default="results/r1_threshold.jsonl")
a = ap.parse_args(); SEEDS = [int(x) for x in a.seeds.split(",")]; EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]
R = [d for d in load(a.dump) if d["task"] in EVAL and d["seed"] in SEEDS]
def sc(d, k):
    if k == "meta": return sum(unit_rank(np.load(f"/var/tmp/cfrisk/preds/{p}_{a.tag}/{d['task']}_s{d['seed']}_{d['family']}.npy")) for p in a.preds)
    if k == "rankavg": return sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"])
    return d["X"][:, d["names"].index(k)]
K = ["meta"] + G3_LIST; res = {}
S = {(id(d), k): sc(d, k) for d in R for k in K}
for q in [0.05, 0.1, 0.2, 0.3, "spearman"]:
    per = {}
    for T in EVAL:
        te = [d for d in R if d["task"] == T]
        m = {k: float(np.mean([spearman(S[(id(d), k)], d["e_rr"]) if q == "spearman" else auroc(S[(id(d), k)], d["e_rr"] >= np.quantile(d["e_rr"], 1 - q)) for d in te])) for k in K}
        b = max(G3_LIST, key=lambda k: m[k]); per[T] = dict(meta=m["meta"], best=b, best_val=m[b], margin=m["meta"] - m[b])
    res[str(q)] = dict(per_task=per, mean_margin=float(np.mean([p["margin"] for p in per.values()])), n_pos=int(sum(p["margin"] > 0 for p in per.values())),
                       mean_meta=float(np.mean([p["meta"] for p in per.values()])), mean_best=float(np.mean([p["best_val"] for p in per.values()])))
    print(f"q={q}: MetaCFR-S {res[str(q)]['mean_meta']:.3f} vs oracle-best {res[str(q)]['mean_best']:.3f}  margin {res[str(q)]['mean_margin']:+.4f}  positive {res[str(q)]['n_pos']}/6")
open(os.path.join(ROOT, a.out), "a").write(json.dumps(dict(exp="threshold", preds=a.preds, tag=a.tag, seeds=SEEDS, dump=a.dump, res=res, **git_info())) + "\n")
