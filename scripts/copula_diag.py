"""A31/E4 diagnostic for the rank-invariance argument: across tasks, the marginal scales of features and errors differ
by orders of magnitude, while their rank dependence (Spearman with the error, within file) is similar.
Usage: python scripts/copula_diag.py [--dump DIR] [--seeds 0-4]  -> results/r1_copula.jsonl"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from cfrisk_synth import spearman
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot"); ap.add_argument("--seeds", default="0-4")
a = ap.parse_args(); lo, hi = map(int, a.seeds.split("-"))
TASKS = ["lift", "can", "square", "pullcube", "pokecube", "liftpeg"]; FAMS = ["support", "local", "uniform", "flip"]
F = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord"]
med, rho = {}, {}
for t in TASKS:
    m, r = [], []
    for s in range(lo, hi + 1):
        for f in FAMS:
            p = f"{a.dump}/{t}_s{s}_{f}.npz"
            if not os.path.exists(p): continue
            z = np.load(p); names = [str(n) for n in z["feat_names"]]; X = z["X"][:, [names.index(k) for k in F]]
            m.append(np.log10(np.maximum(np.median(np.c_[X, z["e_rr"]], 0), 1e-12)))
            r.append([spearman(X[:, j], z["e_rr"]) for j in range(len(F))])
    med[t], rho[t] = np.mean(m, 0), np.mean(r, 0)
T = [t for t in TASKS if t in med]
M = np.array([med[t] for t in T]); Rh = np.array([rho[t] for t in T])
spread_log10 = (M.max(0) - M.min(0))                     # orders of magnitude between tasks, per feature (+ error)
C = np.corrcoef(Rh)                                       # similarity of the rank-dependence profiles between tasks
rec = dict(exp="copula_diag", dump=a.dump, seeds=a.seeds, tasks=T, feats=F + ["e_rr"],
           median_log10=M.tolist(), spearman_with_err=Rh.tolist(), spread_log10=spread_log10.tolist(),
           profile_corr_offdiag_mean=float(C[~np.eye(len(T), dtype=bool)].mean()), profile_corr_min=float(C.min()), **git_info())
open(os.path.join(ROOT, "results/r1_copula.jsonl"), "a").write(json.dumps(rec) + "\n")
print("orders of magnitude across tasks:", dict(zip(F + ["e_rr"], np.round(spread_log10, 2))))
print("Spearman with error per task:"); [print(f"  {t:9s}", np.round(rho[t], 2)) for t in T]
print("profile corr between tasks: mean off-diag %.3f, min %.3f" % (rec["profile_corr_offdiag_mean"], rec["profile_corr_min"]))
