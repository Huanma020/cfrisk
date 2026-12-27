"""A51 (dev, path 2b): variants of the cross-task gain correction (see dec_corr.py). OPE error on all states per task.
Variants: corr (target g/s), blends with g^ and g^_OI, shrinkage g^ + lam*(corr - g^), +ctx (file-level means of the
signed standardised inputs appended to every row), resid_oi (correct g^_OI instead)."""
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
            sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
            ctx = np.array([sg[:, 0].mean(), sg[:, 1].mean(), np.median(sg[:, 2]), (z["gh"] > 0).mean(), (z["gh_oi"] > 0).mean(), z["gh_oi"].std() / sc])
            X = np.concatenate([np.stack([rk(z["X"][:, j]) for j in range(z["X"].shape[1])], 1), sg], 1)
            R.append(dict(task=T, seed=s, X=X, Xc=np.concatenate([X, np.tile(ctx, (len(X), 1))], 1), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
out = {}
for T in EVAL:
    tr = [d for d in R if d["task"] != T]; te = [d for d in R if d["task"] == T]; y = np.concatenate([d["g"] / d["sc"] for d in tr])
    m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), y); mc = xgb.XGBRegressor(**P).fit(np.concatenate([d["Xc"] for d in tr]), y); acc = {}
    L = np.concatenate([np.concatenate([d["X"][:, -3:-1], np.ones((len(d["X"]), 1))], 1) for d in tr]); w = np.linalg.lstsq(L, y, rcond=None)[0]   # linear baseline on g^/s, g^_OI/s
    for d in te:
        g = d["g"]; c = m.predict(d["X"]) * d["sc"]; cc = mc.predict(d["Xc"]) * d["sc"]; rr, oi = d["gh"], d["goi"]
        E = {"rr": rr, "oi": oi, "corr": c, "corr_ctx": cc, "rr+oi": (rr + oi) / 2, "rr+oi+corr": (rr + oi + c) / 3, "rr+corr": (rr + c) / 2, "oi+corr": (oi + c) / 2, "rr+oi+ctx": (rr + oi + cc) / 3}
        lin = (d["X"][:, -3:-1] @ w[:2] + w[2]) * d["sc"]; E["lin"] = lin; E["rr+lin"] = (rr + lin) / 2
        for k, v in E.items(): acc.setdefault(k, {}).setdefault(d["seed"], []).append(abs(v.mean() - g.mean()))
    out[T] = {k: [float(np.mean(v[s])) for s in SEEDS] for k, v in acc.items()}
    print(f"{T:9s} " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in out[T].items()), flush=True)
print("MEAN      " + "  ".join(f"{k} {np.mean([np.mean(out[T][k]) for T in EVAL]):.3f}" for k in out[EVAL[0]]))
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_corr2", split=a.split, res=out)) + "\n")
