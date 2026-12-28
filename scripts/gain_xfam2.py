"""A73 (dev seeds of the eleven tasks + MW-dev only; exploratory): can the corrector cross simulator families?
Leave-one-FAMILY-out (lfo): targets of one family, sources = all tasks of the two other families.
Pooled leave-one-task-out (pool): sources = all other tasks of all three families.
Variants: base | bal (each source family gets equal total weight) | iw (source rows weighted by a domain classifier's
odds of belonging to the target file set, clipped to [0.05, 20], using the twelve factual inputs only) | ctx (per-file
descriptors appended: mean and std of every input over the file, corr(g^, g^_O)) | ctx+bal | ctx+iw.
Eleven: sources seeds 0-4, targets seeds 5-9. MW-dev: seeds 0-4 as sources and as targets."""
import json, os, sys
import numpy as np, xgboost as xgb
sys.argv = [sys.argv[0], "xfam"] + sys.argv[1:]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "scripts/gain_mw.py")).read().split("mode = sys.argv[1]")[0]; exec(src)
setting = sys.argv[2]; VAR = sys.argv[3:] or ["base", "bal", "iw", "ctx", "ctx+bal", "ctx+iw"]
fam = lambda T: "mw" if T.startswith("mw_") else ("rm" if T in RM else "ms")
def ctx(d):
    X = d["X"]; c = np.concatenate([X.mean(0), X.std(0), [np.corrcoef(X[:, 0], X[:, 1])[0, 1]]]).astype(np.float32); return np.concatenate([X, np.tile(c, (len(X), 1))], 1)
SRC = [d for T in ELEVEN for s in range(5) for d in load(T, s)] + [d for T in MW for s in range(5) for d in load(T, s)]
TGT = [d for T in ELEVEN for s in range(5, 10) for d in load(T, s)] + [d for d in SRC if d["task"].startswith("mw_")]
for d in SRC + TGT:
    if "Xc" not in d: d["Xc"] = ctx(d)
CP = dict(n_estimators=100, max_depth=5, learning_rate=0.1, subsample=0.5, tree_method="hist", device="cuda", random_state=0)
def run(tr, te, v):
    key = "Xc" if "ctx" in v else "X"; X = np.concatenate([d[key] for d in tr]); y = np.concatenate([d["g"] / d["sc"] for d in tr]); w = np.ones(len(y), np.float32)
    if "bal" in v:
        f = np.concatenate([np.full(len(d["g"]), fam(d["task"])) for d in tr])
        for k in set(f): w[f == k] = len(f) / (f == k).sum() / len(set(f))
    if "iw" in v:
        Xt = np.concatenate([d["X"] for d in te]); Xs = np.concatenate([d["X"] for d in tr]); r = np.random.default_rng(0); n = min(len(Xt), len(Xs), 400000)
        a, b = r.choice(len(Xs), n, replace=False), r.choice(len(Xt), n, replace=False)
        c = xgb.XGBClassifier(**CP).fit(np.concatenate([Xs[a], Xt[b]]), np.r_[np.zeros(n), np.ones(n)]); p = np.clip(c.predict_proba(Xs)[:, 1], 1e-4, 1 - 1e-4); w = np.clip(p / (1 - p), 0.05, 20).astype(np.float32)
    m = xgb.XGBRegressor(**P).fit(X, y, sample_weight=w); return ope([m.predict(d[key]) * d["sc"] for d in te], te)
out = {}
for T in ELEVEN + MW:
    te = [d for d in TGT if d["task"] == T]; tr = [d for d in SRC if (fam(d["task"]) != fam(T) if setting == "lfo" else d["task"] != T)]
    o = {"gh": ope([d["gh"] for d in te], te)}
    for v in VAR: o[v] = run(tr, te, v)
    out[T] = o; print(f"{T:30s} " + "  ".join(f"{k} {x:.3f}" for k, x in o.items()), flush=True)
for nm, grp in [("RoboMimic", [t for t in ELEVEN if t in RM]), ("ManiSkill", [t for t in ELEVEN if t not in RM]), ("eleven", ELEVEN), ("MW-dev", MW)]:
    print(f"{nm:10s} " + "  ".join(f"{k} {np.mean([out[T][k] for T in grp]):.4f} ({sum(out[T][k] < out[T]['gh'] for T in grp)}/{len(grp)})" for k in ["gh"] + VAR))
open(os.path.join(ROOT, "results/gain_xfam2.jsonl"), "a").write(json.dumps(dict(exp="gain_xfam2", setting=setting, per_task=out)) + "\n")
