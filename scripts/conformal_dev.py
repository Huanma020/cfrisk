"""A12 item 5: split-conformal upper bound on the residual-reuse error e_rr, calibrated on the OTHER evaluation tasks
(LOTO, tune split) and applied to the held-out task. Task scale normalisation by a factual quantity: per file,
s = median of the raw robs feature (observed residual of the logged transition). Variants:
  abs      : bound = q * s
  ens      : bound = q * (s + ens_contrast)         (normalised by the ensemble contrast spread)
  mondrian : abs, with q per decile of a FIXED factual risk score (rank sum of ens_contrast and robs) - no learned model
Reports coverage at alpha=0.1 (target >= 0.9) overall and in the top risk decile, and bound size relative to mean e_rr."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import glob, numpy as np
from provenance import git_info
EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; ALPHA = 0.1
F = []
for f in sorted(glob.glob("/var/tmp/cfrisk/dump_robot/*.npz")):
    z = np.load(f); t, s = str(z["mech"]), int(z["seed"])
    if t not in EVAL or s > 4: continue
    n = [str(x) for x in z["feat_names"]]; X = z["X"]; robs, ens = X[:, n.index("robs")], X[:, n.index("ens_contrast")]
    rk = lambda x: np.argsort(np.argsort(x)) / (len(x) - 1)
    F.append(dict(task=t, seed=s, family=str(z["family"]), e=z["e_rr"], s=np.median(robs), ens=ens, dec=np.minimum((rk(rk(ens) + rk(robs)) * 10).astype(int), 9)))


def norm(d, v): return d["e"] / (d["s"] if v in ("abs", "mondrian") else d["s"] + d["ens"])
def bound(d, v, q): return q[d["dec"]] * d["s"] if v == "mondrian" else q * (d["s"] if v == "abs" else d["s"] + d["ens"])


res = {}
for v in ["abs", "ens", "mondrian"]:
    per = {}
    for T in EVAL:
        cal = [d for d in F if d["task"] != T]; te = [d for d in F if d["task"] == T]
        if v == "mondrian":
            q = np.array([np.quantile(np.concatenate([norm(d, v)[d["dec"] == b] for d in cal]), 1 - ALPHA) for b in range(10)])
        else:
            q = np.quantile(np.concatenate([norm(d, v) for d in cal]), 1 - ALPHA)
        cov = [np.mean(d["e"] <= bound(d, v, q)) for d in te]; covtop = [np.mean((d["e"] <= bound(d, v, q))[d["dec"] == 9]) for d in te]
        size = [np.mean(bound(d, v, q)) / np.mean(d["e"]) for d in te]
        fam = {f: float(np.mean([c for c, d in zip(cov, te) if d["family"] == f])) for f in ["support", "local", "uniform", "flip"]}
        per[T] = dict(cov=float(np.mean(cov)), cov_min_file=float(np.min(cov)), cov_topdecile=float(np.mean(covtop)), rel_size=float(np.mean(size)), cov_family=fam)
    res[v] = per
    print(f"{v:9s} " + "  ".join(f"{T[:5]} cov {p['cov']:.2f} (min {p['cov_min_file']:.2f}, top10% {p['cov_topdecile']:.2f}) size {p['rel_size']:.1f}" for T, p in per.items()))
open(os.path.join(ROOT, "results/conformal_dev.jsonl"), "a").write(json.dumps(dict(exp="conformal_dev", split="tune", alpha=ALPHA, res=res, **git_info())) + "\n")
