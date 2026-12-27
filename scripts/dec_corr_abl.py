"""A55 (dev): ablations and baselines for the gain correction; LOTO over eleven tasks, dev seeds 0-4, Huber XGBoost
with the A51 settings. Input sets:
  full      all dump_dec2 features (ranks) + signed g^/s, g^_OI/s, t-statistic   (the method)
  signed    only the three signed inputs                    (baseline: a learned nonlinear shrinkage of the estimates)
  base      ten base features (ranks) + signed g^/s          (baseline: standard features, standard learner)
  no_gain   v1 + v3 (ranks) + signed g^/s                   (without the gain-ensemble features)
  no_v3     full without the per-coordinate v3 features
Also a per-family diagnosis of the mean signed error for --diag tasks."""
import argparse, json, os
import numpy as np, xgboost as xgb
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=["full", "signed", "base", "no_gain", "no_v3"]); ap.add_argument("--diag", nargs="*", default=["rollball", "pullcube"]); ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--six_only", type=int, default=0); a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1); FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = [] if a.six_only else ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; R = []
for dump, tasks in [("/var/tmp/cfrisk/dump_dec2", SIX), ("/var/tmp/cfrisk/dump_dec2x", NEW)]:
    for T in tasks:
        for s in SEEDS:
            for f in FAMS:
                z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
                raw = {k: z["X"][:, n.index(k)] for k in ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
                ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]), lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
                R.append(dict(task=T, seed=s, fam=f, n=n, ratio=ratio, Xr=np.stack([rk(z["X"][:, j]) for j in range(len(n))], 1), sg=np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
n = R[0]["n"]; GAIN = ["gh_abs", "cost_obs", "ens_g_std", "g_tstat_abs", "sign_dis", "goi_diff", "cost_tr", "robs_proj"]; print("features:", n, flush=True)
V1 = n[:10]; ix = lambda names: [j for j, k in enumerate(n) if k in names]; V3 = [k for k in n if k not in V1 and k not in GAIN]
def inputs(d, s):
    if s == "full": return np.concatenate([d["Xr"], d["sg"]], 1)
    if s == "signed": return d["sg"]
    if s == "full_ratio": return np.concatenate([d["Xr"], d["sg"], d["ratio"]], 1)
    if s == "signed_ratio": return np.concatenate([d["sg"], d["ratio"]], 1)
    if s == "gain_ratio": return np.concatenate([d["Xr"][:, ix(GAIN)], d["sg"], d["ratio"]], 1)
    if s == "base": return np.concatenate([d["Xr"][:, ix(V1)], d["sg"][:, :1]], 1)
    if s == "no_gain": return np.concatenate([d["Xr"][:, ix(V1 + V3)], d["sg"][:, :1]], 1)
    if s == "no_v3": return np.concatenate([d["Xr"][:, ix(V1 + GAIN)], d["sg"]], 1)
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
def extra(acc, k, d, v):
    g = d["g"]; acc.setdefault("rmse_" + k, {}).setdefault(d["seed"], []).append(np.sqrt(np.mean((v - g) ** 2)) / d["sc"])
    pts = [(np.mean((v > t) * (g < 0)), np.mean((v > t) * g)) for t in np.quantile(v, np.linspace(0, 0.995, 100))]
    for B in [0.02, 0.06]: acc.setdefault(f"gain{B}_" + k, {}).setdefault(d["seed"], []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]) / d["sc"])
out = {}
for T in SIX + NEW:
    tr = [d for d in R if d["task"] != T]; te = [d for d in R if d["task"] == T]; ytr = np.concatenate([d["g"] / d["sc"] for d in tr]); acc = {}
    for s in a.sets:
        m = xgb.XGBRegressor(**P).fit(np.concatenate([inputs(d, s) for d in tr]), ytr)
        for d in te:
            c = m.predict(inputs(d, s)) * d["sc"]; acc.setdefault(s, {}).setdefault(d["seed"], []).append(abs(c.mean() - d["g"].mean()))
            if s == "full": d["c"] = c
            extra(acc, s, d, c)
    L = np.concatenate([np.concatenate([d["sg"][:, :2], np.ones((len(d["g"]), 1))], 1) for d in tr]); w = np.linalg.lstsq(L, ytr, rcond=None)[0]
    for d in te:
        for k, v in {"gh": d["gh"], "goi": d["goi"], "avg": (d["gh"] + d["goi"]) / 2, "lin": (d["sg"][:, :2] @ w[:2] + w[2]) * d["sc"]}.items(): extra(acc, k, d, v)
        for k, v in {"avg": (d["gh"] + d["goi"]) / 2, "lin": (d["sg"][:, :2] @ w[:2] + w[2]) * d["sc"]}.items(): acc.setdefault(k, {}).setdefault(d["seed"], []).append(abs(v.mean() - d["g"].mean()))
    for d in te:
        for k in ["gh", "goi"]: acc.setdefault(k, {}).setdefault(d["seed"], []).append(abs(d[k].mean() - d["g"].mean()))
    out[T] = {k: [float(np.mean(v[s])) for s in SEEDS] for k, v in acc.items()}
    print(f"{T:9s} rr {np.mean(out[T]['gh']):.3f} oi {np.mean(out[T]['goi']):.3f}  " + "  ".join(f"{s} {np.mean(out[T][s]):.3f}" for s in a.sets), flush=True)
    if T in a.diag and "full" in a.sets:
        for f in FAMS:
            dd = [d for d in te if d["fam"] == f]
            print(f"   {f:8s} mean g {np.mean([d['g'].mean() for d in dd]):+.3f}  rr {np.mean([d['gh'].mean() for d in dd]):+.3f}  oi {np.mean([d['goi'].mean() for d in dd]):+.3f}  corr {np.mean([d['c'].mean() for d in dd]):+.3f}  sd g {np.mean([d['g'].std() for d in dd]):.2f} sd rr {np.mean([d['sc'] for d in dd]):.2f}")
for nm, G in [("SIX", SIX), ("NEW", NEW), ("ALL", SIX + NEW)]:
    print(f"MEAN {nm}  rr {np.mean([np.mean(out[T]['gh']) for T in G]):.3f} oi {np.mean([np.mean(out[T]['goi']) for T in G]):.3f}  " + "  ".join(f"{s} {np.mean([np.mean(out[T][s]) for T in G]):.3f}" for s in a.sets))
ALLK = ["gh", "goi", "avg", "lin"] + a.sets
for pre, nm in [("", "OPE err"), ("rmse_", "RMSE/s"), ("gain0.02_", "gain/s @harm<=.02"), ("gain0.06_", "gain/s @harm<=.06")]:
    print(f"{nm:18s} " + "  ".join(f"{k} {np.mean([np.mean(out[T][pre + k]) for T in SIX + NEW]):.4f}" for k in ALLK))
    if pre: print("   per task: " + " | ".join(f"{T[:5]} " + " ".join(f"{np.mean(out[T][pre + k]):.3f}" for k in ["gh", "goi", a.sets[0]]) for T in SIX + NEW))
for s in a.sets[1:]:
    w = sum(np.mean(out[T][a.sets[0]]) < np.mean(out[T][s]) for T in SIX + NEW); sig = sum(stats.ttest_rel(out[T][a.sets[0]], out[T][s]).pvalue < 0.05 and np.mean(out[T][a.sets[0]]) < np.mean(out[T][s]) for T in SIX + NEW)
    print(f"{a.sets[0]} lower than {s} on {w}/{len(SIX + NEW)} tasks (p<0.05 on {sig})")
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/dec_dev2.jsonl"), "a").write(json.dumps(dict(exp="dec_corr_abl", sets=a.sets, seeds=a.seeds, six_only=a.six_only, res=out)) + "\n")
