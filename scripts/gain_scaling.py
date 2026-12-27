"""A58 (dev): number of source tasks vs error of the gain correction. Tune seeds 0-4, eleven tasks. For every target
task and k in {1,2,4,6,8,10}, five random subsets of k source tasks (all ten once for k=10); method inputs and
settings as in scripts/gain_final4.py. Output: results/gain_scaling.jsonl (one line per target)."""
import argparse, json, os, sys, zlib
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--targets", nargs="+", required=True); a = ap.parse_args()
FAMS = ["support", "local", "uniform", "flip"]; SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(T, s):
    out = []; dump = "/var/tmp/cfrisk/dump_dec2" if T in SIX else "/var/tmp/cfrisk/dump_dec2x"
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        out.append(dict(task=T, seed=s, X=np.concatenate([np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1), ratio], 1), g=z["g"], gh=z["gh"], sc=sc))
    return out
R = {T: [d for s in range(5) for d in load(T, s)] for T in TASKS}
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
for T in a.targets:
    src = [t for t in TASKS if t != T]; res = {"rr": float(np.mean([abs(d["gh"].mean() - d["g"].mean()) for d in R[T]]))}
    for k in [1, 2, 4, 6, 8, 10]:
        vals = []
        for rep in range(1 if k == 10 else 5):
            rng = np.random.default_rng(zlib.crc32(f"{T}-{k}-{rep}".encode())); sub = src if k == 10 else list(rng.choice(src, size=k, replace=False))
            tr = [d for t in sub for d in R[t]]; m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr]))
            vals.append(dict(sub=[str(x) for x in sub], ope=float(np.mean([abs((m.predict(d["X"]) * d["sc"]).mean() - d["g"].mean()) for d in R[T]]))))
        res[str(k)] = vals; print(T, k, f"{np.mean([v['ope'] for v in vals]):.3f}", f"(rr {res['rr']:.3f})", flush=True)
    open(os.path.join(ROOT, "results/gain_scaling.jsonl"), "a").write(json.dumps(dict(exp="gain_scaling", target=T, res=res)) + "\n")
