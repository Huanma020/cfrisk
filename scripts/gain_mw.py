"""A72: the unchanged corrector on Meta-World dev tasks (MW-dev; data/mw_split.json). Modes:
  zero    sources = the eleven RoboMimic/ManiSkill tasks (dev seeds 0-9) -> every MW-dev task (seeds 0-4)
  loto    leave-one-task-out inside MW-dev (sources: 24 MW-dev tasks; also 24 + eleven; trees on signed inputs, 24)
  xfam    RoboMimic / ManiSkill targets (test seeds 5-9, sources seeds 0-4): other simulator only; other simulator + MW-dev;
          MW-dev only
  scale   MW-dev targets, k random MW-dev source tasks (k = 1, 2, 4, 8, 16; 2 subsets)
Appends to results/gain_mw.jsonl. No MW-held-out file is read."""
import json, os, sys
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"; MWD = os.path.expanduser("~/cfrisk_data/mw/dump_dec2mw"); FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; ELEVEN = SIX + NEW; RM = ["can", "lift", "square", "tool_hang"]
MW = json.load(open(os.path.join(ROOT, "data/mw_split.json")))["dev"]
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(T, s):
    out = []; dump = MWD if T.startswith("mw_") else (f"{R}/dump_dec2" if T in SIX else f"{R}/dump_dec2x")
    assert not T.startswith("mw_") or T in MW
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, fam=f, X=np.concatenate([sg, ratio], 1).astype(np.float32), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return out
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
def fit(tr, cols=slice(None)): return xgb.XGBRegressor(**P).fit(np.concatenate([d["X"][:, cols] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr]))
def ope(est, te):   # mean over files of |mean estimate - mean g|; also per family and rmse/s
    return float(np.mean([abs(e.mean() - d["g"].mean()) for e, d in zip(est, te)]))
def score(te, models):
    o = {"gh": ope([d["gh"] for d in te], te), "goi": ope([d["goi"] for d in te], te), "avg": ope([(d["gh"] + d["goi"]) / 2 for d in te], te)}
    for k, (m, cols) in models.items():
        pr = [m.predict(d["X"][:, cols]) * d["sc"] for d in te]; o[k] = ope(pr, te)
        o[k + "_fam"] = {f: ope([p for p, d in zip(pr, te) if d["fam"] == f], [d for d in te if d["fam"] == f]) for f in FAMS}
        o[k + "_rmse"] = float(np.mean([np.sqrt(np.mean((p - d["g"]) ** 2)) / d["sc"] for p, d in zip(pr, te)]))
    o["gh_fam"] = {f: ope([d["gh"] for d in te if d["fam"] == f], [d for d in te if d["fam"] == f]) for f in FAMS}; o["gh_rmse"] = float(np.mean([np.sqrt(np.mean((d["gh"] - d["g"]) ** 2)) / d["sc"] for d in te]))
    return o
def show(out, keys):
    for T, o in out.items(): print(f"{T:30s} " + "  ".join(f"{k} {o[k]:.3f}" for k in keys if k in o), flush=True)
    print(f"{'MEAN':30s} " + "  ".join(f"{k} {np.mean([o[k] for o in out.values() if k in o]):.4f}" for k in keys))
    for k in keys[3:]: print(f"  {k}: below gh on {sum(o[k] < o['gh'] for o in out.values() if k in o)}/{len(out)}, below goi {sum(o[k] < o['goi'] for o in out.values() if k in o)}, below avg {sum(o[k] < o['avg'] for o in out.values() if k in o)}")
mode = sys.argv[1]; rng = np.random.default_rng(0); out = {}; ALL = slice(None); S3 = slice(0, 3)
if mode != "xfam": M = [d for T in MW for s in range(5) for d in load(T, s)]
if mode == "zero":
    m = fit([d for T in ELEVEN for s in range(10) for d in load(T, s)])
    for T in MW: out[T] = score([d for d in M if d["task"] == T], {"zero": (m, ALL)})
    show(out, ["gh", "goi", "avg", "zero"])
elif mode == "loto":
    E = [d for T in ELEVEN for s in range(10) for d in load(T, s)]
    for T in MW:
        tr = [d for d in M if d["task"] != T]; out[T] = score([d for d in M if d["task"] == T], {"mw24": (fit(tr), ALL), "mw24+11": (fit(tr + E), ALL), "signed": (fit(tr, S3), S3)})
        show({T: out[T]}, ["gh", "goi", "avg", "mw24", "mw24+11", "signed"])
    show(out, ["gh", "goi", "avg", "mw24", "mw24+11", "signed"]); print("mw24 below signed on", sum(o["mw24"] < o["signed"] for o in out.values()))
elif mode == "xfam":
    M = [d for T in MW for s in range(5) for d in load(T, s)]; TR = [d for T in ELEVEN for s in range(5) for d in load(T, s)]; TE = [d for T in ELEVEN for s in range(5, 10) for d in load(T, s)]
    mm = fit(M)
    for T in ELEVEN:
        other = [d for d in TR if (d["task"] in RM) != (T in RM)]; same = [d for d in TR if (d["task"] in RM) == (T in RM) and d["task"] != T]
        out[T] = score([d for d in TE if d["task"] == T], {"other": (fit(other), ALL), "other+mw": (fit(other + M), ALL), "mw": (mm, ALL), "same": (fit(same), ALL), "same+mw": (fit(same + M), ALL), "all10+mw": (fit(same + other + M), ALL)})
        show({T: out[T]}, ["gh", "goi", "avg", "other", "other+mw", "mw", "same", "same+mw", "all10+mw"])
    show(out, ["gh", "goi", "avg", "other", "other+mw", "mw", "same", "same+mw", "all10+mw"])
elif mode == "scale":
    for T in MW:
        oth = [t for t in MW if t != T]; te = [d for d in M if d["task"] == T]; o = {"gh": ope([d["gh"] for d in te], te), "goi": 0.0, "avg": 0.0}
        for k in [1, 2, 4, 8, 16]:
            v = []
            for _ in range(2):
                S = set(rng.choice(oth, k, replace=False)); m = fit([d for d in M if d["task"] in S]); v.append(ope([m.predict(d["X"]) * d["sc"] for d in te], te))
            o[f"k{k}"] = float(np.mean(v))
        out[T] = o; show({T: o}, ["gh", "goi", "avg", "k1", "k2", "k4", "k8", "k16"])
    show(out, ["gh", "goi", "avg", "k1", "k2", "k4", "k8", "k16"])
open(os.path.join(ROOT, "results/gain_mw.jsonl"), "a").write(json.dumps(dict(exp="gain_mw", mode=mode, n_mw=len(MW), per_task=out)) + "\n")
