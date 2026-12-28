"""A70 (dev seeds; no criterion; written in response to review points W1/W3). Train seeds 0-4, test seeds 5-9, LOTO.
  select   action selection: every test event has four alternative actions (one per family) and the logged action
           (gain 0). An estimator picks the alternative with the largest estimated gain if that estimate is > 0, else
           keeps the logged action. Reported: mean true gain of the choice / s_all, the oracle value, the share of the
           oracle value obtained, and the rate of harmful picks (chosen alternative has true gain < 0).
  mixed    sources = all tasks of the OTHER simulator + k tasks of the SAME simulator (k = 0..3; up to 4 random subsets).
Appends to results/gain_decide.jsonl."""
import json, os, sys, itertools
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
        out.append(dict(task=T, seed=s, fam=f, X=np.concatenate([sg, ratio], 1), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return out
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
TR = [d for T in TASKS for s in range(5) for d in load(T, s)]; TE = [d for T in TASKS for s in range(5, 10) for d in load(T, s)]; rng = np.random.default_rng(0)
def fit(tr, cols=slice(None)): return xgb.XGBRegressor(**P).fit(np.concatenate([d["X"][:, cols] for d in tr]), np.concatenate([d["g"] / d["sc"] for d in tr]))
ope = lambda m, te: float(np.mean([abs((m.predict(d["X"]) * d["sc"]).mean() - d["g"].mean()) for d in te]))
mode = sys.argv[1]; out = {}
if mode == "select":
    EST = ["gh", "goi", "avg", "signed", "method"]
    for T in TASKS:
        tr = [d for d in TR if d["task"] != T]; m = fit(tr); ms = fit(tr, slice(0, 3)); acc = {k: {"val": [], "harm": [], "take": []} for k in EST}; orc = []
        for s in range(5, 10):
            fl = [d for d in TE if d["task"] == T and d["seed"] == s]; assert [d["fam"] for d in fl] == FAMS and len({len(d["g"]) for d in fl}) == 1
            G = np.stack([d["g"] for d in fl], 1); sa = np.concatenate([d["gh"] for d in fl]).std() + 1e-9
            E = dict(gh=np.stack([d["gh"] for d in fl], 1), goi=np.stack([d["goi"] for d in fl], 1), signed=np.stack([ms.predict(d["X"][:, :3]) * d["sc"] for d in fl], 1), method=np.stack([m.predict(d["X"]) * d["sc"] for d in fl], 1)); E["avg"] = (E["gh"] + E["goi"]) / 2
            orc.append(float(np.maximum(G.max(1), 0).mean() / sa))
            for k in EST:
                j = E[k].argmax(1); take = E[k].max(1) > 0; gj = G[np.arange(len(j)), j]
                acc[k]["val"].append(float(np.where(take, gj, 0).mean() / sa)); acc[k]["harm"].append(float((take & (gj < 0)).mean())); acc[k]["take"].append(float(take.mean()))
        o = {"oracle": float(np.mean(orc))}
        for k in EST: o.update({f"val_{k}": float(np.mean(acc[k]["val"])), f"harm_{k}": float(np.mean(acc[k]["harm"])), f"take_{k}": float(np.mean(acc[k]["take"])), f"val_seeds_{k}": acc[k]["val"]})
        out[T] = o; print(f"{T:9s} oracle {o['oracle']:.3f} | " + "  ".join(f"{k} {o['val_'+k]:+.3f}/{o['harm_'+k]:.2f}" for k in EST), flush=True)
    print("MEAN      oracle %.3f | " % np.mean([out[T]["oracle"] for T in TASKS]) + "  ".join(f"{k} {np.mean([out[T]['val_'+k] for T in TASKS]):+.4f}/{np.mean([out[T]['harm_'+k] for T in TASKS]):.3f}" for k in EST))
    for b in ["gh", "goi", "avg", "signed"]: print("method > %s on %d/11 tasks" % (b, sum(out[T]["val_method"] > out[T]["val_" + b] for T in TASKS)))
else:
    for T in TASKS:
        same = [t for t in TASKS if (t in RM) == (T in RM) and t != T]; other = [t for t in TASKS if (t in RM) != (T in RM)]; te = [d for d in TE if d["task"] == T]
        o = {"gh": float(np.mean([abs(d["gh"].mean() - d["g"].mean()) for d in te]))}
        for k in range(0, 4):
            if k > len(same): continue
            subs = list(itertools.combinations(same, k)); subs = [subs[i] for i in rng.permutation(len(subs))[:4]]
            o[f"k{k}"] = float(np.mean([ope(fit([d for d in TR if d["task"] in other or d["task"] in S]), te) for S in subs]))
        for k in range(1, 4):   # same-simulator tasks alone, for reference
            if k > len(same): continue
            subs = list(itertools.combinations(same, k)); subs = [subs[i] for i in rng.permutation(len(subs))[:4]]
            o[f"same{k}"] = float(np.mean([ope(fit([d for d in TR if d["task"] in S]), te) for S in subs]))
        out[T] = o; print(f"{T:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in o.items()), flush=True)
    K = list(out["can"]); print("MEAN      " + "  ".join(f"{k} {np.mean([out[T][k] for T in TASKS]):.4f}" for k in K))
    for grp, nm in [(RM, "RoboMimic targets"), ([t for t in TASKS if t not in RM], "ManiSkill targets")]: print(f"{nm:18s}" + "  ".join(f"{k} {np.mean([out[T][k] for T in grp]):.4f}" for k in K))
open(os.path.join(ROOT, "results/gain_decide.jsonl"), "a").write(json.dumps(dict(exp="gain_decide", mode=mode, per_task=out)) + "\n")
