"""A50 (dev, path 2): decision-aware detectors on dump_dec2, leave-one-task-out, XGBoost with fixed defaults.
Feature sets: old = v1+v3+gh_abs+cost_obs (the registered decision-aware inputs); new = old + gain-ensemble features.
Models: risk = regression on the within-file rank of |g^ - g|; adopt = classifier of g > 0 with signed inputs.
Metrics per task (mean over seeds and families):
  AUROC of the top-20% decision errors, vs the best single score in hindsight (old list + all new single scores);
  selective OPE error |mean g^ - mean g| on kept states, keep 0.5..1.0;
  harm-constrained gain: max mean realised gain over a 100-point threshold sweep with harmful-adoption rate <= B."""
import argparse, glob, json, os, sys
import numpy as np, xgboost as xgb
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_dec2"); a = ap.parse_args()
SEEDS = range(0, 5) if a.split == "tune" else range(5, 10); EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; FAMS = ["support", "local", "uniform", "flip"]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)
def auroc(s, y):
    r = rk(s) * (len(s) - 1) + 1; n1 = y.sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
NEW = ["ens_g_std", "g_tstat_abs", "sign_dis", "goi_diff", "cost_tr", "robs_proj"]; G3 = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord"]
R = []
for T in EVAL:
    for s in SEEDS:
        for f in FAMS:
            z = np.load(f"{a.dump}/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]
            Xr = np.stack([rk(z["X"][:, j]) for j in range(len(n))], 1); e = z["e_rr"]
            sg = np.stack([rk(z["gh"]), rk(z["gh_oi"]), rk(z["g_tstat"]), (z["gh"] > 0).astype(float), (z["gh_oi"] > 0).astype(float)], 1)
            R.append(dict(task=T, seed=s, fam=f, n=n, Xr=Xr, raw=z["X"], e=e, er=rk(e), g=z["g"], gh=z["gh"], ts=z["g_tstat"], sg=sg))
n = R[0]["n"]; iold = [j for j, k in enumerate(n) if k not in NEW[:]] ; inew = list(range(len(n)))
iold = [j for j, k in enumerate(n) if k not in NEW]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
QO = np.round(np.arange(0.5, 1.01, 0.1), 1); BUD = [0.02, 0.04, 0.06]; out = {}
def sweep(score, g): return [(np.mean((score > t) * (g < 0)), np.mean((score > t) * g)) for t in np.quantile(score, np.linspace(0, 0.995, 100))]
for T in EVAL:
    tr = [d for d in R if d["task"] != T]; te = [d for d in R if d["task"] == T]
    M = {}
    for name, idx in [("risk_old", iold), ("risk_new", inew)]:
        M[name] = xgb.XGBRegressor(**P).fit(np.concatenate([d["Xr"][:, idx] for d in tr]), np.concatenate([d["er"] for d in tr]))
    for name, idx in [("adopt_old", iold), ("adopt_new", inew)]:
        sgc = (lambda d: d["sg"][:, [0, 3]]) if name == "adopt_old" else (lambda d: d["sg"])
        M[name] = (xgb.XGBClassifier(**P).fit(np.concatenate([np.concatenate([d["Xr"][:, idx], sgc(d)], 1) for d in tr]), np.concatenate([(d["g"] > 0).astype(int) for d in tr])), sgc)
    acc = {}
    for d in te:
        e, g, gh = d["e"], d["g"], d["gh"]; y = e >= np.quantile(e, 0.8); S = {k: d["raw"][:, n.index(k)] for k in G3 + ["gh_abs"] + NEW}
        S["rankavg"] = sum(rk(S[k]) for k in ["ens_contrast", "contrast_norm", "ilo_coord"]); S["g_tstat_abs"] = -S["g_tstat_abs"]
        S["risk_old"] = M["risk_old"].predict(d["Xr"][:, iold]); S["risk_new"] = M["risk_new"].predict(d["Xr"][:, inew]); S["oracle"] = e
        for k, v in S.items():
            acc.setdefault("au_" + k, []).append(auroc(v, y)); r = rk(v)
            acc.setdefault("ope_" + k, []).append(np.mean([abs(gh[r <= q].mean() - g[r <= q].mean()) for q in QO]))
        acc.setdefault("ope_none", []).append(abs(gh.mean() - g.mean()))
        A = {"kappa": gh, "tstat": d["ts"]}
        for name in ["adopt_old", "adopt_new"]:
            m, sgc = M[name]; idx = iold if name == "adopt_old" else inew; A[name] = m.predict_proba(np.concatenate([d["Xr"][:, idx], sgc(d)], 1))[:, 1]
        for k, v in A.items():
            pts = sweep(v, g)
            for B in BUD: acc.setdefault(f"gain_{k}@{B}", []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]))
        acc.setdefault("gain_best", []).append(np.mean(np.maximum(g, 0)))
        ps = d["seed"]; 
    # per-seed AUROC for the margin
    out[T] = {k: float(np.mean(v)) for k, v in acc.items()}
    singles = ["au_" + k for k in G3 + ["rankavg", "gh_abs"] + NEW]; b = max(singles, key=lambda k: out[T][k]); out[T]["best_single"] = b
    print(f"{T:9s} AUROC old {out[T]['au_risk_old']:.3f} new {out[T]['au_risk_new']:.3f} best {b[3:]} {out[T][b]:.3f} | OPE none {out[T]['ope_none']:.3f} ens {out[T]['ope_ens_contrast']:.3f} gh {out[T]['ope_gh_abs']:.3f} ensg {out[T]['ope_ens_g_std']:.3f} old {out[T]['ope_risk_old']:.3f} new {out[T]['ope_risk_new']:.3f} orc {out[T]['ope_oracle']:.3f} | gain@.02 k {out[T]['gain_kappa@0.02']:.4f} t {out[T]['gain_tstat@0.02']:.4f} ao {out[T]['gain_adopt_old@0.02']:.4f} an {out[T]['gain_adopt_new@0.02']:.4f} best {out[T]['gain_best']:.3f}", flush=True)
mean = lambda k: float(np.mean([out[T][k] for T in EVAL]))
print("MEAN AUROC: old %.4f new %.4f best-single %.4f | margin old %+.4f new %+.4f" % (mean("au_risk_old"), mean("au_risk_new"), np.mean([out[T][out[T]["best_single"]] for T in EVAL]), np.mean([out[T]["au_risk_old"] - out[T][out[T]["best_single"]] for T in EVAL]), np.mean([out[T]["au_risk_new"] - out[T][out[T]["best_single"]] for T in EVAL])))
print("MEAN OPE: " + "  ".join(f"{k} {mean('ope_' + k):.3f}" for k in ["none", "ens_contrast", "gh_abs", "ens_g_std", "goi_diff", "g_tstat_abs", "risk_old", "risk_new", "oracle"]))
for B in BUD: print(f"MEAN gain@harm<={B}: " + "  ".join(f"{k} {mean(f'gain_{k}@{B}'):.4f}" for k in ["kappa", "tstat", "adopt_old", "adopt_new"]) + f"  (take-all-positive {mean('gain_best'):.3f})")
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_dev2", split=a.split, res=out)) + "\n")
