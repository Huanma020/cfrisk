"""A64/A65 (dev seeds only; added after the held-out scoring, no criterion): further baselines for the gain correction.
  nn1, nn5   matching estimator without a world model (scripts/gain_nn.py)
  pc_lin     target-only proxy calibration, linear map of (g^, g^_O) fitted on the target's own neighbour-proxy events
  pc_xgb     same data, XGBoost (pseudo-Huber) on the three signed inputs
  pc_shift   target-only additive bias correction: g^ minus the mean proxy error of g^
  method     cross-task corrector (identical to scripts/gain_final4.py), trained on --train_seeds of the other ten tasks
OPE error = |mean estimate - mean g| per file, mean over the four families; test seeds --seeds."""
import argparse, json, os
import numpy as np, xgboost as xgb
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"
ap = argparse.ArgumentParser(); ap.add_argument("--train_seeds", default="0,1,2,3,4"); ap.add_argument("--seeds", default="5,6,7,8,9"); a = ap.parse_args()
L = lambda s: [int(x) for x in s.split(",")]; TRS, TES = L(a.train_seeds), L(a.seeds); FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(T, s):
    out = []; dump = f"{R}/dump_dec2" if T in SIX else f"{R}/dump_dec2x"
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, fam=f, sg=sg, X=np.concatenate([sg, ratio], 1), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return out
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
TR = [d for T in TASKS for s in TRS for d in load(T, s)]; KEYS = ["gh", "goi", "nn1", "nn5", "pc_shift", "pc_lin", "pc_xgb", "method"]; out = {}
for T in TASKS:
    tr = [d for d in TR if d["task"] != T]; m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr])); acc = {k: {} for k in KEYS}
    for s in TES:
        pz = np.load(f"{R}/dump_pcal/{T}_s{s}.npz"); ps = pz["gh"].std() + 1e-9; A = np.stack([pz["gh"], pz["gh_oi"], np.ones(len(pz["gh"]))], 1); w = np.linalg.lstsq(A, pz["g_px"], rcond=None)[0]
        px = xgb.XGBRegressor(**P).fit(np.stack([pz["gh"] / ps, pz["gh_oi"] / ps, np.clip(pz["g_tstat"], -20, 20)], 1), pz["g_px"] / ps); shift = float((pz["gh"] - pz["g_px"]).mean())
        for d in load(T, s):
            nn = np.load(f"{R}/dump_nn/{T}_s{s}_{d['fam']}.npz")
            est = dict(gh=d["gh"], goi=d["goi"], nn1=nn["g_nn1"], nn5=nn["g_nn5"], pc_shift=d["gh"] - shift, pc_lin=d["gh"] * w[0] + d["goi"] * w[1] + w[2],
                       pc_xgb=px.predict(np.stack([d["gh"] / ps, d["goi"] / ps, d["sg"][:, 2]], 1)) * ps, method=m.predict(d["X"]) * d["sc"])
            for k in KEYS: acc[k].setdefault(s, []).append(abs(est[k].mean() - d["g"].mean()))
    out[T] = {k: [float(np.mean(acc[k][s])) for s in TES] for k in KEYS}
    print(f"{T:9s} " + "  ".join(f"{k} {np.mean(out[T][k]):.3f}" for k in KEYS), flush=True)
print("MEAN      " + "  ".join(f"{k} {np.mean([np.mean(out[T][k]) for T in TASKS]):.4f}" for k in KEYS))
for b in KEYS[:-1]:
    d = np.array([np.mean(out[T]["method"]) - np.mean(out[T][b]) for T in TASKS]); print(f"method vs {b:8s}: ratio {np.mean([np.mean(out[T]['method']) for T in TASKS]) / np.mean([np.mean(out[T][b]) for T in TASKS]):.3f}  lower on {(d < 0).sum()}/11")
open(os.path.join(ROOT, "results/gain_baselines2.jsonl"), "a").write(json.dumps(dict(exp="gain_baselines2", args=vars(a), per_task=out)) + "\n")
