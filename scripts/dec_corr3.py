"""A51 (dev, path 2b): gain correction with the shrinkage weight chosen without the target task.
est = g^ + lam * (corr - g^). For target T, lam is chosen on the training tasks by an inner leave-one-task-out
(model fit on four tasks, OPE error on the fifth, mean over the five; grid 0, .25, .5, .75, 1); the final model is
fit on all five training tasks. Reports OPE error on all states per task and seed for rr, oi, corr, nested."""
import argparse, json, os
import numpy as np, xgboost as xgb
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); a = ap.parse_args()
SEEDS = range(0, 5) if a.split == "tune" else range(5, 10); EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; FAMS = ["support", "local", "uniform", "flip"]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1); GRID = [0, 0.25, 0.5, 0.75, 1.0]
R = []
for T in EVAL:
    for s in SEEDS:
        for f in FAMS:
            z = np.load(f"/var/tmp/cfrisk/dump_dec2/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9
            X = np.concatenate([np.stack([rk(z["X"][:, j]) for j in range(z["X"].shape[1])], 1), np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)], 1)
            R.append(dict(task=T, seed=s, X=X, g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
fit = lambda tr: xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr]))
ope = lambda d, c, lam: abs((d["gh"] + lam * (c - d["gh"])).mean() - d["g"].mean())
out = {}
for T in EVAL:
    src = [t for t in EVAL if t != T]; inner = {l: [] for l in GRID}
    for S in src:
        m = fit([d for d in R if d["task"] in src and d["task"] != S]); per = {l: [] for l in GRID}
        for d in [d for d in R if d["task"] == S]:
            c = m.predict(d["X"]) * d["sc"]
            for l in GRID: per[l].append(ope(d, c, l) / d["sc"])      # scale-free so that tasks weigh equally
        for l in GRID: inner[l].append(np.mean(per[l]))
    lam = min(GRID, key=lambda l: np.mean(inner[l])); m = fit([d for d in R if d["task"] in src]); acc = {}
    for d in [d for d in R if d["task"] == T]:
        c = m.predict(d["X"]) * d["sc"]
        for k, v in {"rr": ope(d, c, 0), "oi": abs(d["goi"].mean() - d["g"].mean()), "corr": ope(d, c, 1), "half": ope(d, c, 0.5), "nested": ope(d, c, lam)}.items(): acc.setdefault(k, {}).setdefault(d["seed"], []).append(v)
    out[T] = {k: [float(np.mean(v[s])) for s in SEEDS] for k, v in acc.items()}; out[T]["lam"] = lam
    print(f"{T:9s} lam {lam}  " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in out[T].items() if k != "lam") + "  inner " + " ".join(f"{np.mean(inner[l]):.3f}" for l in GRID), flush=True)
print("MEAN      " + "  ".join(f"{k} {np.mean([np.mean(out[T][k]) for T in EVAL]):.3f}" for k in ["rr", "oi", "corr", "half", "nested"]))
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_corr3", split=a.split, res=out)) + "\n")
