"""A71: episode success after a one-chunk decision. Per event the estimator picks the alternative (support, local,
uniform, flip) with the largest estimated gain if that estimate is > 0, else keeps the logged chunk; the outcome is the
success of the episode continued with the behaviour policy (scripts/episode_outcome.py). New tasks (placesphere,
pullcubetool, peginsert; seeds 0-9): corrector trained on all eleven tasks, dev seeds 0-9. liftpeg, pokecube, pullcube
(seeds 5-9): leave-one-task-out, trained on seeds 0-4. Appends to results/gain_episode.jsonl."""
import json, os, sys
import numpy as np
from scipy import stats
sys.argv = [sys.argv[0], "xfam"]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(ROOT, "scripts/gain_mw.py")).read().split("mode = sys.argv[1]")[0])
EPI = os.path.expanduser("~/cfrisk_data/epi"); NEWT = ["placesphere", "pullcubetool", "peginsert"]; OLD = ["liftpeg", "pokecube", "pullcube"]
def loadn(T, s):
    global R; r0 = R
    if T in NEWT:
        import builtins
        out = []
        for f in FAMS:
            z = np.load(f"{R}/dump_dec2n/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
            raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
            ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                              lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
            sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
            out.append(dict(task=T, seed=s, fam=f, X=np.concatenate([sg, ratio], 1).astype(np.float32), g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
        return out
    return load(T, s)
A10 = [d for T in ELEVEN for s in range(10) for d in load(T, s)]; EST = ["logged", "gh", "goi", "avg", "signed", "method", "oracle1", "best"]; rows = {}
for T in NEWT + OLD:
    tr = A10 if T in NEWT else [d for d in A10 if d["task"] != T and d["seed"] < 5]; m = fit(tr); ms = fit(tr, S3 if False else slice(0, 3)); per = {k: [] for k in EST}; take = {k: [] for k in EST}
    for s in (range(10) if T in NEWT else range(5, 10)):
        z = np.load(f"{EPI}/{T}_s{s}.npz"); idx, succ = z["idx"], z["succ"].astype(float); fl = loadn(T, s)
        E = dict(gh=np.stack([d["gh"][idx] for d in fl], 1), goi=np.stack([d["goi"][idx] for d in fl], 1), signed=np.stack([ms.predict(d["X"][idx][:, :3]) * d["sc"] for d in fl], 1),
                 method=np.stack([m.predict(d["X"][idx]) * d["sc"] for d in fl], 1), oracle1=np.stack([d["g"][idx] for d in fl], 1)); E["avg"] = (E["gh"] + E["goi"]) / 2
        per["logged"].append(succ[:, 0].mean()); per["best"].append(succ.max(1).mean()); take["logged"].append(0.0); take["best"].append(1.0)
        for k, e in E.items():
            j = e.argmax(1); tk = e.max(1) > 0; per[k].append(np.where(tk, succ[np.arange(len(j)), 1 + j], succ[:, 0]).mean()); take[k].append(tk.mean())
    o = {k: float(np.mean(v)) for k, v in per.items()}; o.update({"take_" + k: float(np.mean(v)) for k, v in take.items()}); o["seeds"] = {k: [float(x) for x in v] for k, v in per.items()}
    for b in ["logged", "gh", "avg", "signed"]: o["p_method_vs_" + b] = float(stats.ttest_rel(per["method"], per[b])[1])
    rows[T] = o; print(f"{T:13s} " + "  ".join(f"{k} {o[k]:.4f}" for k in EST) + " | take " + " ".join(f"{k} {o['take_'+k]:.2f}" for k in ["gh", "avg", "method"]) + " | p vs " + " ".join(f"{b} {o['p_method_vs_'+b]:.3f}" for b in ["logged", "gh", "avg", "signed"]), flush=True)
print("MEAN          " + "  ".join(f"{k} {np.mean([rows[T][k] for T in rows]):.4f}" for k in EST))
open(os.path.join(ROOT, "results/gain_episode.jsonl"), "a").write(json.dumps(dict(exp="gain_episode", per_task=rows)) + "\n")
