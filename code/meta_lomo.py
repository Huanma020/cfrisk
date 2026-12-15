"""Cross-system risk detector (MetaCFR), leave-one-group-out. numpy only.

Train on per-query FACTUAL features from several systems where twin ground truth exists, test on a held-out
system using its factual features only. Features are log-transformed and rank-normalised WITHIN each system
(file) so that scale differences between systems do not leak. Model: linear ridge on [features, pairwise products]
predicting the within-system rank of log R_rr (query-level risk). Usage:
    python3 meta_lomo.py DUMP_DIR --group mech [--out results/meta.jsonl]
Reports, per held-out group, AUROC(top-20% R_rr) of MetaCFR vs every single feature, and the switching error.
"""
import argparse, glob, json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfrisk_synth import auroc, ranks, naurc, run_meta

def unit_rank(x):
    return ranks(x) / max(len(x) - 1, 1)

def load(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f, allow_pickle=False)
        X = np.log(np.maximum(z["X"], 1e-12))
        Xr = np.stack([unit_rank(X[:, j]) for j in range(X.shape[1])], 1)
        out.append(dict(mech=str(z["mech"]), policy=str(z["policy"]), p=int(z["p"]), seed=int(z["seed"]), family=str(z["family"]),
                        names=[str(n) for n in z["feat_names"]], X=Xr, y=unit_rank(np.log(np.maximum(z["R_rr"], 1e-12))),
                        R_rr=z["R_rr"], R_oi=z["R_oi"], e_rr=z["e_rr"], e_oi=z["e_oi"]))
    return out

def design(X):
    iu = np.triu_indices(X.shape[1], 1)
    return np.concatenate([X, X[:, iu[0]] * X[:, iu[1]]], 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("--group", default="mech")
    ap.add_argument("--D", type=int, default=256); ap.add_argument("--reg", type=float, default=1e-3)
    ap.add_argument("--out", default=""); a = ap.parse_args()
    import time; t0 = time.time()
    data = load(a.dump); names = data[0]["names"]; rng = np.random.default_rng(0)
    groups = sorted(set(d[a.group] for d in data)); recs = []
    for g in groups:
        tr = [d for d in data if d[a.group] != g]; te = [d for d in data if d[a.group] == g]
        Xtr = design(np.concatenate([d["X"] for d in tr])); ytr = np.concatenate([d["y"] for d in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Phi = np.concatenate([(Xtr - mu) / sd, np.ones((len(Xtr), 1))], 1)
        w = np.linalg.solve(Phi.T @ Phi + a.reg * len(Phi) * np.eye(Phi.shape[1]), Phi.T @ ytr)
        pred = lambda X: np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1) @ w
        res = {"held_out": g, "n_files": len(te), "auroc": {}, "naurc": {}}
        RA = ["ens_contrast", "contrast_norm", "ilo_coord"]        # cfrisk_synth 'rankavg': hand-built combination, extra baseline
        for k in ["meta", "rankavg"] + names:
            au, na = [], []
            for d in te:
                if k == "meta": s = pred(design(d["X"]))
                elif k == "rankavg": s = sum(d["X"][:, names.index(r)] for r in RA)
                else: s = d["X"][:, names.index(k)]
                au.append(auroc(s, d["R_rr"] >= np.quantile(d["R_rr"], 0.8))); na.append(naurc(s, d["e_rr"], rng))
            res["auroc"][k] = float(np.mean(au)); res["naurc"][k] = float(np.mean(na))
        best = max(names, key=lambda k: res["auroc"][k])
        res["best_single"] = best; res["meta_minus_best"] = res["auroc"]["meta"] - res["auroc"][best]
        res["meta_minus_rankavg"] = res["auroc"]["meta"] - res["auroc"]["rankavg"]
        recs.append(res)
        print(f"{g:10s} meta {res['auroc']['meta']:.3f}  best single {best} {res['auroc'][best]:.3f}  act_dist {res['auroc']['act_dist']:.3f}  diff {res['meta_minus_best']:+.3f}  rankavg {res['auroc']['rankavg']:.3f} meta-rankavg {res['meta_minus_rankavg']:+.3f}  nAURC meta {res['naurc']['meta']:.3f} rankavg {res['naurc']['rankavg']:.3f} best {res['naurc'][best]:.3f}")
    if a.out:
        with open(a.out, "a") as fh:
            for r in recs: fh.write(json.dumps({"exp": "meta_lomo", "group": a.group, "args": vars(a), **r,
                                                "wall_s": time.time() - t0, **run_meta(__file__)}) + "\n")

if __name__ == "__main__":
    main()
