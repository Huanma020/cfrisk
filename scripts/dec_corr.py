"""A50 (dev, path 2b): cross-task correction of the predicted gain. Target g / s_file with s_file = std of g^ in the
file (factual scale); inputs: within-file ranks of all dump_dec2 features plus g^/s, g^_OI/s, clipped t-statistic.
LOTO, XGBoost fixed defaults. Metrics: OPE error |mean est - mean g| on all states and per-query RMSE / s, for
g^ (residual reuse), g^_OI (model prediction) and the corrected gain; harm-constrained gain with each as the score."""
import argparse, json, os
import numpy as np, xgboost as xgb
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); a = ap.parse_args()
SEEDS = range(0, 5) if a.split == "tune" else range(5, 10); EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; FAMS = ["support", "local", "uniform", "flip"]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)
R = []
for T in EVAL:
    for s in SEEDS:
        for f in FAMS:
            z = np.load(f"/var/tmp/cfrisk/dump_dec2/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9
            X = np.concatenate([np.stack([rk(z["X"][:, j]) for j in range(z["X"].shape[1])], 1), (z["gh"] / sc)[:, None], (z["gh_oi"] / sc)[:, None], np.clip(z["g_tstat"], -20, 20)[:, None]], 1)
            R.append(dict(task=T, X=X, g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
BUD = [0.02, 0.04, 0.06]; out = {}
for T in EVAL:
    tr = [d for d in R if d["task"] != T]; te = [d for d in R if d["task"] == T]
    m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr])); acc = {}
    for d in te:
        g = d["g"]; E = {"rr": d["gh"], "oi": d["goi"], "corr": m.predict(d["X"]) * d["sc"]}
        for k, v in E.items():
            acc.setdefault("ope_" + k, []).append(abs(v.mean() - g.mean())); acc.setdefault("rmse_" + k, []).append(np.sqrt(np.mean((v - g) ** 2)) / d["sc"])
            pts = [(np.mean((v > t) * (g < 0)), np.mean((v > t) * g)) for t in np.quantile(v, np.linspace(0, 0.995, 100))]
            for B in BUD: acc.setdefault(f"gain_{k}@{B}", []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]))
    out[T] = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"{T:9s} " + "  ".join(f"{k} {out[T][k]:.4f}" for k in ["ope_rr", "ope_oi", "ope_corr", "rmse_rr", "rmse_oi", "rmse_corr", "gain_rr@0.02", "gain_corr@0.02", "gain_rr@0.06", "gain_corr@0.06"]), flush=True)
print("MEAN      " + "  ".join(f"{k} {np.mean([out[T][k] for T in EVAL]):.4f}" for k in out[EVAL[0]]))
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_corr", split=a.split, res=out)) + "\n")
