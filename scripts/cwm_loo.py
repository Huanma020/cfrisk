"""A89 step B/C: do the coefficients transfer between CWM benchmarks without target twins? From the dumps of scripts/cwm_ab.py
(physical coordinates and feature space). For each target dataset: (a) two constants fitted on the twins of the source datasets
(least squares pooled with each source weighted 1/sum t^2); (b) TwinPrior learner (scripts/sys_eval.py: boosted trees, v3 context,
clipped to [0, 1.5]) fitted on the source datasets' queries. Source sets: `other_sim` = base datasets of the other simulators
(hand, fetch, cup); `all_other` = every other dataset of a different simulator, dials included.
usage (~/envs/cfrisk-gbdt, GPU): python scripts/cwm_loo.py DUMPDIR -> results/cwm_loo.jsonl"""
import glob, json, os, sys
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0); rng = np.random.default_rng(0)
def load(p, sp):
    z = dict(np.load(p)); N, E, K1 = z["feat_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"])
    nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    g["X"] = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    g["N"], g["W"], g["var"] = N, z["W"], float(z[f"{sp}_var"]); return g
sse = lambda g, a, b: g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]
def consts(src):
    S = {k: sum(g[k].sum() / g["tt"].sum() for g in src) for k in ("rr", "cc", "rc", "rt", "ct")}; return np.linalg.solve(np.array([[S["rr"], S["rc"]], [S["rc"], S["cc"]]]), [S["rt"], S["ct"]])
def prior(src):
    idx = [rng.choice(len(g["tt"]), min(20000, len(g["tt"])), replace=False) for g in src]; X = np.concatenate([g["X"][i] for g, i in zip(src, idx)]); q = {k: np.concatenate([g[k][i] for g, i in zip(src, idx)]) for k in ("rr", "cc", "rc", "rt", "ct")}
    w = np.concatenate([np.full(len(i), 1 / g["tt"].mean()) for g, i in zip(src, idx)]); al = np.zeros(len(X))
    for _ in range(3):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((q["ct"] - al * q["rc"]) / (q["cc"] + 1e-12), -5, 5), sample_weight=w * q["cc"] + 1e-12); be = mb.predict(X)
        ma = xgb.XGBRegressor(**P).fit(X, np.clip((q["rt"] - be * q["rc"]) / (q["rr"] + 1e-12), -5, 5), sample_weight=w * q["rr"] + 1e-12); al = ma.predict(X)
    return ma, mb
sim = lambda n: n.split("_")[0]; names = sorted(os.path.basename(p)[:-len("_dinov2s_cls.npz")] for p in glob.glob(f"{sys.argv[1]}/*_dinov2s_cls.npz")); out = dict(exp="cwm_loo", datasets=names, res={})
for sp in ("phys", "feat"):
    G = {n: load(f"{sys.argv[1]}/{n}_dinov2s_cls.npz", sp) for n in names}
    for tgt in names:
        g = G[tgt]; T = g["tt"].reshape(g["N"], -1).sum(1); per = lambda e: e.reshape(g["N"], -1).sum(1); row = dict(model=per(sse(g, 0, 1)), reuse=per(sse(g, 1, 1))); info = {}
        for tag, src in (("other_sim", [n for n in names if n in ("hand", "fetch", "cup") and sim(n) != sim(tgt)]), ("all_other", [n for n in names if sim(n) != sim(tgt)])):
            if not src: continue
            a_, b_ = consts([G[n] for n in src]); row[f"const_{tag}"] = per(sse(g, a_, b_)); M = prior([G[n] for n in src]); al, be = np.clip(M[0].predict(g["X"]), 0, 1.5), np.clip(M[1].predict(g["X"]), 0, 1.5); row[f"prior_{tag}"] = per(sse(g, al, be))
            info[tag] = dict(sources=src, alpha=float(a_), beta=float(b_), prior_alpha=float(np.average(al, weights=g["rr"])), prior_beta=float(np.average(be, weights=g["cc"])))
        r = dict(R2_t={k: float(1 - v.sum() / T.sum()) for k, v in row.items()}, R2_cf={k: float(1 - v.sum() / g["var"]) for k, v in row.items()}, info=info, vs_reuse_ci={k: np.quantile([(w @ (row["reuse"] - v)) / (w @ T) for w in g["W"]], [.025, .975]).tolist() for k, v in row.items() if k not in ("model", "reuse")})
        out["res"][f"{sp}/{tgt}"] = r; print(f"{sp} {tgt:15s} R2_cf " + " ".join(f"{k} {v:.3f}" for k, v in r["R2_cf"].items()) + " | " + " ".join(f"{t}: const ({i['alpha']:.2f},{i['beta']:.2f}) prior ({i['prior_alpha']:.2f},{i['prior_beta']:.2f})" for t, i in info.items()), flush=True)
open(f"{ROOT}/results/cwm_loo.jsonl", "a").write(json.dumps(out) + "\n")
