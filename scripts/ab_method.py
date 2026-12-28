"""Stage 0b: per-query alpha(x), beta(x) predicted from dimensionless factual features (boosted trees, alternating
weighted least squares on the standardised state residual), trained on other systems.
Y^(a') = mu(z,a) + alpha(x) r + beta(x) c.  Features (all in units of the training increment std; no batch scale):
log |c|, log |r|, log ens(c), log ens(a), log ens(c)/|c|, log |r|/|c|, cos(r,c), action distance per active action dim.
Settings: within (leave-one-task-out inside the target's family), xfam (sources = the other families), pool (all other tasks).
Six tasks: sources seeds 0-4, targets 5-9. MW-dev: seeds 0-1, sources and targets.
Reported per target family: state R2 of rr / oi / ab; gain OPE error and RMSE/s of rr / oi / ab."""
import json, os, sys, glob
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AB = "/var/tmp/cfrisk/ab"; FAMS = ["support", "local", "uniform", "flip"]; rng = np.random.default_rng(0)
fam_of = lambda T: "mw" if T.startswith("mw_") else ("rm" if T in ("can", "lift", "square", "tool_hang") else "ms"); NSUB = int(os.environ.get("NSUB", 3000))
P = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
def feats(z, f):
    m = z["active"]; D = m.sum(); r = z["r"][:, m].astype(np.float64); c = z[f"c_{f}"][:, m].astype(np.float64); nr = np.linalg.norm(r, axis=1) / np.sqrt(D) + 1e-9; nc = np.linalg.norm(c, axis=1) / np.sqrt(D) + 1e-9
    ec = np.linalg.norm(z[f"ens_{f}"][:, m], axis=1) / np.sqrt(D) + 1e-9; ea = np.linalg.norm(z["ens_a"][:, m], axis=1) / np.sqrt(D) + 1e-9; na = max(int((np.abs(z[f"c_{f}"]).sum() > 0)), 1)
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), (r * c).sum(1) / (nr * nc * D), z[f"adist_{f}"] / np.sqrt(z["n_act"])], 1).astype(np.float32)
    return X, r, c, z[f"t_{f}"][:, m].astype(np.float64)
def load(p):
    z = dict(np.load(p)); T, s = os.path.basename(p)[:-4].rsplit("_s", 1); z["n_act"] = 16 if T.startswith("mw_") else 28; out = []
    for f in FAMS:
        X, r, c, t = feats(z, f); out.append(dict(task=T, seed=int(s), fam=f, X=X, rr=(r * r).sum(1), cc=(c * c).sum(1), rc=(r * c).sum(1), rt=(r * t).sum(1), ct=(c * t).sum(1), tt=(t * t).sum(1), z=z))
    return out
ALL = [d for p in sorted(glob.glob(f"{AB}/*.npz")) for d in load(p)]; tasks = sorted({d["task"] for d in ALL})
is_src = lambda d: d["task"].startswith("mw_") or d["seed"] < 5; is_tgt = lambda d: d["task"].startswith("mw_") or d["seed"] >= 5
def fit(tr):
    sub = [rng.choice(len(d["rr"]), min(NSUB, len(d["rr"])), replace=False) for d in tr]; cat = lambda k: np.concatenate([d[k][i] for d, i in zip(tr, sub)])
    X, rr, cc, rc, rt, ct = cat("X"), cat("rr"), cat("cc"), cat("rc"), cat("rt"), cat("ct"); w = 1.0 / np.concatenate([np.full(len(i), (d["tt"].mean() + 1e-9)) for d, i in zip(tr, sub)])   # each file's target variance = 1
    al = np.zeros(len(X)); be = np.ones(len(X)); ma = mb = None
    for it in range(3):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((ct - al * rc) / (cc + 1e-12), -5, 5), sample_weight=w * cc + 1e-12); be = mb.predict(X)
        ma = xgb.XGBRegressor(**P).fit(X, np.clip((rt - be * rc) / (rr + 1e-12), -5, 5), sample_weight=w * rr + 1e-12); al = ma.predict(X)
    return ma, mb
def evalf(d, ma, mb):
    al, be = ma.predict(d["X"]), mb.predict(d["X"]); sse = lambda a_, b_: (d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum(); sst = d["tt"].sum(); z = d["z"]; f = d["fam"]
    cost = lambda s: np.linalg.norm((s - z["goal"]) / z["sdo"], axis=1); cy = cost(z["y"]); g = cy - cost(z[f"ycf_{f}"])
    gain = lambda a_, b_: cy - cost(z["base"] + (np.reshape(a_, (-1, 1)) * z["r"] + np.reshape(b_, (-1, 1)) * z[f"c_{f}"]) * z["sd_d"]); grr, goi, gab = gain(1, 1), gain(0, 1), gain(al, be); sc = grr.std() + 1e-9
    return dict(r2_rr=1 - sse(1, 1) / sst, r2_oi=1 - sse(0, 1) / sst, r2_ab=1 - sse(al, be) / sst, ope_rr=abs(grr.mean() - g.mean()), ope_oi=abs(goi.mean() - g.mean()), ope_ab=abs(gab.mean() - g.mean()),
                rm_rr=np.sqrt(np.mean((grr - g) ** 2)) / sc, rm_oi=np.sqrt(np.mean((goi - g) ** 2)) / sc, rm_ab=np.sqrt(np.mean((gab - g) ** 2)) / sc, alpha=al.mean(), beta=be.mean())
out = {}
for setting in sys.argv[1:] or ["within", "xfam"]:
    res = {}
    for T in tasks:
        if setting == "xfam" and T != [t for t in tasks if fam_of(t) == fam_of(T)][0]: m = cache
        else:
            tr = [d for d in ALL if is_src(d) and d["task"] != T and ((fam_of(d["task"]) == fam_of(T)) if setting == "within" else (fam_of(d["task"]) != fam_of(T)) if setting == "xfam" else True)]; m = fit(tr); cache = m
        E = [evalf(d, *m) for d in ALL if is_tgt(d) and d["task"] == T]; res[T] = {k: float(np.mean([e[k] for e in E])) for k in E[0]}
        res[T]["fam"] = {f: {k: float(np.mean([e[k] for e, d in zip(E, [d for d in ALL if is_tgt(d) and d["task"] == T]) if d["fam"] == f])) for k in ["r2_rr", "r2_oi", "r2_ab", "ope_rr", "ope_ab", "alpha", "beta"]} for f in FAMS}
    out[setting] = res
    for grp in ["rm", "ms", "mw"]:
        x = [res[T] for T in res if fam_of(T) == grp]; mean = lambda k: np.mean([q[k] for q in x]); n = lambda a, b: sum(q[a] < q[b] for q in x)
        print(f"[{setting:6s}] {grp} n={len(x):2d} | state R2 rr {mean('r2_rr'):.3f} oi {mean('r2_oi'):.3f} ab {mean('r2_ab'):.3f} | gain OPE rr {mean('ope_rr'):.4f} oi {mean('ope_oi'):.4f} ab {mean('ope_ab'):.4f} (ab<rr {n('ope_ab','ope_rr')}/{len(x)}) | RMSE/s rr {mean('rm_rr'):.3f} oi {mean('rm_oi'):.3f} ab {mean('rm_ab'):.3f} (ab<rr {n('rm_ab','rm_rr')}/{len(x)})", flush=True)
        for f in FAMS: print(f"          {f:8s} R2 rr {np.mean([q['fam'][f]['r2_rr'] for q in x]):.3f} oi {np.mean([q['fam'][f]['r2_oi'] for q in x]):.3f} ab {np.mean([q['fam'][f]['r2_ab'] for q in x]):.3f} | OPE rr {np.mean([q['fam'][f]['ope_rr'] for q in x]):.4f} ab {np.mean([q['fam'][f]['ope_ab'] for q in x]):.4f} | alpha {np.mean([q['fam'][f]['alpha'] for q in x]):.2f} beta {np.mean([q['fam'][f]['beta'] for q in x]):.2f}")
open(os.path.join(ROOT, "results/ab_method.jsonl"), "a").write(json.dumps(dict(exp="ab_method", nsub=NSUB, out=out)) + "\n")
