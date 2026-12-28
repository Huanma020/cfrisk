"""A62: frozen corrector on tasks never used for any choice (PlaceSphere, PullCubeTool; dev-style seeds 0-9). The
corrector (inputs, settings as in scripts/gain_final4.py) is trained once on all eleven tasks, dev seeds 0-9, and applied
once. No criterion was registered; reported whatever the outcome. Also: model prediction, average, and boosted trees on
the three signed inputs (the strongest learned baseline of the held-out scoring). Appends to results/gain_newtask.jsonl."""
import json, os, subprocess, sys
import numpy as np, xgboost as xgb
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = "/var/tmp/cfrisk"; FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; EXT = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]
NEWT = sys.argv[1:] or ["placesphere", "pullcubetool"]
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(dump, T, s):
    out = []
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, fam=f, X=np.concatenate([sg, ratio], 1), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return out
TR = [d for T in SIX for s in range(10) for d in load(f"{R}/dump_dec2", T, s)] + [d for T in EXT for s in range(10) for d in load(f"{R}/dump_dec2x", T, s)]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
Xtr = np.concatenate([d["X"] for d in TR]); ytr = np.concatenate([d["g"] / d["sc"] for d in TR])
m = xgb.XGBRegressor(**P).fit(Xtr, ytr); ms = xgb.XGBRegressor(**P).fit(Xtr[:, :3], ytr)
git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
for T in NEWT:
    E = {k: np.zeros((10, 4)) for k in ["gh", "goi", "avg", "signed", "method"]}; RM = {k: np.zeros((10, 4)) for k in ["gh", "method"]}
    for s in range(10):
        for j, d in enumerate(load(f"{R}/dump_dec2n", T, s)):
            est = dict(gh=d["gh"], goi=d["goi"], avg=(d["gh"] + d["goi"]) / 2, signed=ms.predict(d["X"][:, :3]) * d["sc"], method=m.predict(d["X"]) * d["sc"])
            for k, e in est.items(): E[k][s, j] = abs(e.mean() - d["g"].mean())
            for k in RM: RM[k][s, j] = np.sqrt(np.mean((est[k] - d["g"]) ** 2)) / d["sc"]
    ps = {k: v.mean(1) for k, v in E.items()}; row = dict(exp="gain_newtask", task=T, seeds="0-9", git=git, n_train_files=len(TR))
    for k in E: row["ope_" + k] = float(ps[k].mean())
    for k in E: row["fam_" + k] = {f: float(E[k][:, j].mean()) for j, f in enumerate(FAMS)}
    for b in ["gh", "goi", "avg", "signed"]:
        t, p = stats.ttest_rel(ps["method"], ps[b]); row[f"p_vs_{b}"] = float(p); row[f"seeds_lower_vs_{b}"] = int((ps["method"] < ps[b]).sum())
    row["rmse_gh"] = float(RM["gh"].mean()); row["rmse_method"] = float(RM["method"].mean())
    print(json.dumps(row), flush=True); open(os.path.join(ROOT, "results/gain_newtask.jsonl"), "a").write(json.dumps(row) + "\n")
