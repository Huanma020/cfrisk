"""A67: descriptive breakdown of the frozen corrector on the fourth held-out set (computed after the single scoring of
PROTOCOL_FINAL4; no criterion, no selection; the model, inputs and training data are those of scripts/gain_final4.py and
the mean OPE error printed here must reproduce results/final4_gain.jsonl). Outputs results/gain_describe.json:
per task and family the OPE error and signed bias of residual reuse, model prediction and the corrector, and a binned
calibration curve (bins of g^/s; mean true gain, mean estimates, all in units of s)."""
import json, os
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"; FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW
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
TR = [d for T in SIX for s in range(10) for d in load(f"{R}/dump_dec2", T, s)] + [d for T in NEW for s in range(10) for d in load(f"{R}/dump_dec2x", T, s)]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
EDGES = np.array([-np.inf, -3, -2, -1.5, -1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1, 1.5, 2, 3, np.inf]); out = {}; imp = []
for T in TASKS:
    tr = [d for d in TR if d["task"] != T]; m = xgb.XGBRegressor(**P).fit(np.concatenate([d["X"] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr])); imp.append(m.feature_importances_.tolist())
    seeds = range(50, 60) if T in SIX else range(50, 55); te = [d for s in seeds for d in load(f"{R}/dump_dec2_final4", T, s)]; o = {"fam": {}, "cal": {}}; B = {k: [[] for _ in range(len(EDGES) - 1)] for k in ["g", "gh", "goi", "m"]}
    for d in te:
        v = m.predict(d["X"]) * d["sc"]; f = o["fam"].setdefault(d["fam"], {k: [] for k in ["ope_gh", "ope_goi", "ope_m", "bias_gh", "bias_goi", "bias_m", "mean_g", "rmse_gh", "rmse_m"]}); s = d["sc"]
        for k, e in [("gh", d["gh"]), ("goi", d["goi"]), ("m", v)]: f["ope_" + k].append(float(abs(e.mean() - d["g"].mean()))); f["bias_" + k].append(float((e.mean() - d["g"].mean()) / s))
        f["mean_g"].append(float(d["g"].mean() / s)); f["rmse_gh"].append(float(np.sqrt(np.mean((d["gh"] - d["g"]) ** 2)) / s)); f["rmse_m"].append(float(np.sqrt(np.mean((v - d["g"]) ** 2)) / s))
        b = np.digitize(d["gh"] / s, EDGES[1:-1])
        for j in range(len(EDGES) - 1):
            w = b == j
            if w.any():
                for k, e in [("g", d["g"]), ("gh", d["gh"]), ("goi", d["goi"]), ("m", v)]: B[k][j].append((float(e[w].sum() / s), int(w.sum())))
    o["fam"] = {fm: {k: float(np.mean(x)) for k, x in f.items()} for fm, f in o["fam"].items()}
    o["cal"] = {k: [float(sum(a for a, _ in bb) / max(sum(n for _, n in bb), 1)) for bb in B[k]] for k in B}; o["cal"]["n"] = [int(sum(n for _, n in bb)) for bb in B["g"]]
    o["ope_gh"] = float(np.mean([o["fam"][fm]["ope_gh"] for fm in FAMS])); o["ope_m"] = float(np.mean([o["fam"][fm]["ope_m"] for fm in FAMS])); out[T] = o
    print(f"{T:9s} gh {o['ope_gh']:.3f} method {o['ope_m']:.3f} | " + "  ".join(f"{fm} {o['fam'][fm]['ope_gh']:.3f}>{o['fam'][fm]['ope_m']:.3f}" for fm in FAMS), flush=True)
print("MEAN gh %.4f method %.4f (frozen scoring: 0.2706, 0.1388)" % (np.mean([out[T]["ope_gh"] for T in TASKS]), np.mean([out[T]["ope_m"] for T in TASKS])))
json.dump(dict(per_task=out, importance=imp, edges=[float(x) for x in EDGES[1:-1]]), open(os.path.join(ROOT, "results/gain_describe.json"), "w"))
