"""A66 (exploratory, dev seeds only; after the held-out scoring, no criterion). Variants of the corrector, LOTO over
eleven tasks, train --train_seeds, test --seeds:
  method   frozen corrector (twelve inputs)
  +nn      plus matching-estimator inputs g_nn1/s, g_nn5/s, log d_nn (scripts/gain_nn.py)
  +pc      plus the target-only proxy-calibration prediction / s (XGBoost on the file's own proxy events)
  +nn+pc   both
Intervals: XGBoost quantile regression (5%, 95%) on the method's inputs; coverage and mean width / s on the held-out task;
'cq' = split-conformal adjustment of the two quantiles on the source tasks' seeds not used for fitting is NOT applied
(no target labels exist); reported coverage is the raw cross-task coverage."""
import argparse, json, os
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"
ap = argparse.ArgumentParser(); ap.add_argument("--train_seeds", default="0,1,2,3,4"); ap.add_argument("--seeds", default="5,6,7,8,9"); a = ap.parse_args()
L = lambda s: [int(x) for x in s.split(",")]; TRS, TES = L(a.train_seeds), L(a.seeds); FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
PC = {}
def pcal(T, s):
    if (T, s) not in PC:
        pz = np.load(f"{R}/dump_pcal/{T}_s{s}.npz"); ps = pz["gh"].std() + 1e-9
        PC[(T, s)] = (xgb.XGBRegressor(**P).fit(np.stack([pz["gh"] / ps, pz["gh_oi"] / ps, np.clip(pz["g_tstat"], -20, 20)], 1), pz["g_px"] / ps), ps)
    return PC[(T, s)]
def load(T, s):
    out = []; dump = f"{R}/dump_dec2" if T in SIX else f"{R}/dump_dec2x"; px, ps = pcal(T, s)
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1); nn = np.load(f"{R}/dump_nn/{T}_s{s}_{f}.npz")
        xn = np.stack([nn["g_nn1"] / sc, nn["g_nn5"] / sc, np.log(nn["d_nn"] + 1e-6)], 1); xp = (px.predict(np.stack([z["gh"] / ps, z["gh_oi"] / ps, sg[:, 2]], 1)) * ps / sc)[:, None]
        X = np.concatenate([sg, ratio], 1); out.append(dict(task=T, seed=s, fam=f, g=z["g"], gh=z["gh"], sc=sc, I={"method": X, "+nn": np.concatenate([X, xn], 1), "+pc": np.concatenate([X, xp], 1), "+nn+pc": np.concatenate([X, xn, xp], 1)}))
    return out
TR = [d for T in TASKS for s in TRS for d in load(T, s)]; TE = [d for T in TASKS for s in TES for d in load(T, s)]; KEYS = ["gh", "method", "+nn", "+pc", "+nn+pc"]; out = {}
for T in TASKS:
    RM = ["can", "lift", "square", "tool_hang"]; tr = [d for d in TR if (d["task"] != T if not os.environ.get("XSIM") else (d["task"] in RM) != (T in RM))]; te = [d for d in TE if d["task"] == T]; ytr = np.concatenate([d["g"] / d["sc"] for d in tr]); acc = {}
    for k in KEYS[1:]:
        m = xgb.XGBRegressor(**P).fit(np.concatenate([d["I"][k] for d in tr]), ytr)
        for d in te:
            v = m.predict(d["I"][k]) * d["sc"]; acc.setdefault("ope_" + k, {}).setdefault(d["seed"], []).append(abs(v.mean() - d["g"].mean())); acc.setdefault("rmse_" + k, {}).setdefault(d["seed"], []).append(np.sqrt(np.mean((v - d["g"]) ** 2)) / d["sc"])
    for d in te: acc.setdefault("ope_gh", {}).setdefault(d["seed"], []).append(abs(d["gh"].mean() - d["g"].mean())); acc.setdefault("rmse_gh", {}).setdefault(d["seed"], []).append(np.sqrt(np.mean((d["gh"] - d["g"]) ** 2)) / d["sc"])
    Xtr = np.concatenate([d["I"]["method"] for d in tr]); q = {}
    for al in [0.05, 0.95]:
        PQ = dict(P); PQ.update(objective="reg:quantileerror", quantile_alpha=al); q[al] = xgb.XGBRegressor(**PQ).fit(Xtr, ytr)
    for d in te:
        lo, hi = q[0.05].predict(d["I"]["method"]), q[0.95].predict(d["I"]["method"]); y = d["g"] / d["sc"]
        acc.setdefault("cov", {}).setdefault(d["seed"], []).append(np.mean((y >= lo) & (y <= hi))); acc.setdefault("width", {}).setdefault(d["seed"], []).append(np.mean(hi - lo))
    out[T] = {k: [float(np.mean(v[s])) for s in TES] for k, v in acc.items()}
    print(f"{T:9s} OPE " + "  ".join(f"{k} {np.mean(out[T]['ope_' + k]):.3f}" for k in KEYS) + " | RMSE " + "  ".join(f"{k} {np.mean(out[T]['rmse_' + k]):.3f}" for k in KEYS) + f" | cov90 {np.mean(out[T]['cov']):.3f} width {np.mean(out[T]['width']):.2f}", flush=True)
M = lambda k: float(np.mean([np.mean(out[T][k]) for T in TASKS]))
print("MEAN OPE " + "  ".join(f"{k} {M('ope_' + k):.4f}" for k in KEYS) + " | RMSE " + "  ".join(f"{k} {M('rmse_' + k):.4f}" for k in KEYS) + f" | cov90 {M('cov'):.3f} width {M('width'):.2f}")
open(os.path.join(ROOT, "results/gain_explore.jsonl"), "a").write(json.dumps(dict(exp="gain_explore", xsim=bool(os.environ.get("XSIM")), args=vars(a), per_task=out)) + "\n")
