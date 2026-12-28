"""A68b (dev): diagnosis of cross-simulator failure. xsim sources; input subsets; per-family error; train 0-4, test 5-9."""
import json, os, sys
import numpy as np, xgboost as xgb
sys.argv = sys.argv[:1]; R = "/var/tmp/cfrisk"; FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW; RM = ["can", "lift", "square", "tool_hang"]
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(T, s):
    out = []; dump = f"{R}/dump_dec2" if T in SIX else f"{R}/dump_dec2x"
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, fam=f, X=np.concatenate([sg, ratio], 1), g=z["g"], gh=z["gh"], sc=sc))
    return out
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
TR = [d for T in TASKS for s in range(5) for d in load(T, s)]; TE = [d for T in TASKS for s in range(5, 10) for d in load(T, s)]
SETS = {"all": list(range(12)), "signed": [0, 1, 2], "no_s": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "no_cost": [0, 1, 2, 3, 4, 5, 8, 9, 10], "gh_t": [0, 2], "no_goi": [0, 2, 3, 4, 6, 7, 8, 9, 10, 11]}; res = {k: [] for k in SETS}; rr = []
for T in TASKS:
    other = [t for t in TASKS if (t in RM) != (T in RM)]; tr = [d for d in TR if d["task"] in other]; te = [d for d in TE if d["task"] == T]; y = np.concatenate([d["g"] / d["sc"] for d in tr]); line = f"{T:9s} rr {np.mean([abs(d['gh'].mean() - d['g'].mean()) for d in te]):.3f}"; rr.append(np.mean([abs(d['gh'].mean() - d['g'].mean()) for d in te]))
    for k, c in SETS.items():
        m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"][:, c] for d in tr]), y); e = {f: np.mean([abs((m.predict(d["X"][:, c]) * d["sc"]).mean() - d["g"].mean()) for d in te if d["fam"] == f]) for f in FAMS}
        res[k].append(np.mean(list(e.values()))); line += f" | {k} {res[k][-1]:.3f}" + (" (" + " ".join(f"{e[f]:.2f}" for f in FAMS) + ")" if k == "all" else "")
    print(line, flush=True)
print("MEAN rr %.4f " % np.mean(rr) + "  ".join(f"{k} {np.mean(v):.4f}" for k, v in res.items()))
