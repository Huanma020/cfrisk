"""A54: leave-one-task-out over all eleven tasks (ten source tasks each), dev seeds 0-4. Header of dec_corr_extra:
A52 (dev): task-level test of the frozen Huber gain correction (A51). Train on the six evaluation tasks (dev seeds
0-9, dump_dec2), test on the five extra tasks (dev seeds 0-4, dump_dec2x), which no decision experiment has used."""
import json, os
import numpy as np, xgboost as xgb
from scipy import stats
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1); FAMS = ["support", "local", "uniform", "flip"]
def load(dump, tasks, seeds):
    R = []
    for T in tasks:
        for s in seeds:
            for f in FAMS:
                z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9
                X = np.concatenate([np.stack([rk(z["X"][:, j]) for j in range(z["X"].shape[1])], 1), np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)], 1)
                R.append(dict(task=T, seed=s, fam=f, X=X, g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return R
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]
R = load("/var/tmp/cfrisk/dump_dec2", SIX, range(5)) + load("/var/tmp/cfrisk/dump_dec2x", NEW, range(5))
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
out = {}
for T in SIX + NEW:
    tr = [d for d in R if d["task"] != T]; m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr])); acc = {}
    for d in [d for d in R if d["task"] == T]:
        c = m.predict(d["X"]) * d["sc"]; g = d["g"]
        for k, v in {"rr": d["gh"], "oi": d["goi"], "corr": c}.items():
            acc.setdefault("ope_" + k, {}).setdefault(d["seed"], []).append(abs(v.mean() - g.mean())); acc.setdefault("rmse_" + k, {}).setdefault(d["seed"], []).append(np.sqrt(np.mean((v - g) ** 2)) / d["sc"])
    o = out[T] = {k: [float(np.mean(v[s])) for s in range(5)] for k, v in acc.items()}
    print(f"{T:9s} OPE rr {np.mean(o['ope_rr']):.3f} oi {np.mean(o['ope_oi']):.3f} corr {np.mean(o['ope_corr']):.3f}  p(corr vs rr) {stats.ttest_rel(o['ope_corr'], o['ope_rr']).pvalue:.2g}  p(corr vs oi) {stats.ttest_rel(o['ope_corr'], o['ope_oi']).pvalue:.2g} | RMSE rr {np.mean(o['rmse_rr']):.3f} oi {np.mean(o['rmse_oi']):.3f} corr {np.mean(o['rmse_corr']):.3f}", flush=True)
for nm, G in [("SIX", SIX), ("NEW", NEW), ("ALL", SIX + NEW)]: print(f"MEAN {nm}  " + "  ".join(f"{k} {np.mean([np.mean(out[T][k]) for T in G]):.3f}" for k in ["ope_rr", "ope_oi", "ope_corr", "rmse_rr", "rmse_oi", "rmse_corr"]))
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_corr_loto11", res=out)) + "\n")
