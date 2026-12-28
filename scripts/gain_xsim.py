"""A68 (dev seeds; no criterion): limits of transfer for the frozen corrector. Train seeds 0-4, test seeds 5-9.
  loto      ten other tasks (reference)
  xsim      source tasks from the OTHER simulator only
  samesim   source tasks from the SAME simulator only (target excluded)
  frac f    ten other tasks, a random fraction f of each source file's queries (1%, 10%)
  seeds1    ten other tasks, source seed 0 only"""
import json, os
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"; FAMS = ["support", "local", "uniform", "flip"]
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
        out.append(dict(task=T, seed=s, X=np.concatenate([sg, ratio], 1), g=z["g"], gh=z["gh"], sc=sc))
    return out
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
TR = [d for T in TASKS for s in range(5) for d in load(T, s)]; TE = [d for T in TASKS for s in range(5, 10) for d in load(T, s)]; rng = np.random.default_rng(0); out = {}
def fit(tr, frac=1.0):
    X = np.concatenate([d["X"] for d in tr]); y = np.concatenate([d["g"] / d["sc"] for d in tr])
    if frac < 1: ix = rng.random(len(y)) < frac; X, y = X[ix], y[ix]
    return xgb.XGBRegressor(**P).fit(X, y), len(y)
for T in TASKS:
    same = [t for t in TASKS if (t in RM) == (T in RM) and t != T]; other = [t for t in TASKS if (t in RM) != (T in RM)]; te = [d for d in TE if d["task"] == T]
    cfg = {"loto": ([d for d in TR if d["task"] != T], 1.0), "xsim": ([d for d in TR if d["task"] in other], 1.0), "samesim": ([d for d in TR if d["task"] in same], 1.0),
           "frac0.1": ([d for d in TR if d["task"] != T], 0.1), "frac0.01": ([d for d in TR if d["task"] != T], 0.01), "frac0.001": ([d for d in TR if d["task"] != T], 0.001), "seeds1": ([d for d in TR if d["task"] != T and d["seed"] == 0], 1.0)}
    o = {"gh": float(np.mean([abs(d["gh"].mean() - d["g"].mean()) for d in te]))}
    for k, (tr, fr) in cfg.items():
        m, n = fit(tr, fr); o[k] = float(np.mean([abs((m.predict(d["X"]) * d["sc"]).mean() - d["g"].mean()) for d in te])); o["n_" + k] = n
    out[T] = o; print(f"{T:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in o.items() if not k.startswith("n_")), flush=True)
K = [k for k in out["can"] if not k.startswith("n_")]; print("MEAN      " + "  ".join(f"{k} {np.mean([out[T][k] for T in TASKS]):.4f}" for k in K))
for grp, nm in [(RM, "RoboMimic targets"), ([t for t in TASKS if t not in RM], "ManiSkill targets")]: print(f"{nm:18s}" + "  ".join(f"{k} {np.mean([out[T][k] for T in grp]):.4f}" for k in K))
print({k: out["can"]["n_" + k] for k in K if k != "gh"})
open(os.path.join(ROOT, "results/gain_xsim.jsonl"), "a").write(json.dumps(dict(exp="gain_xsim", per_task=out)) + "\n")
