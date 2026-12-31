"""A100 (diagnostic): non-linear ceiling above linear transport. Per system (every 4th development system) and family, boosted
trees fitted on half of the target's twins predict each coordinate of the twin increment t from (r, c) [all active coordinates],
scored on the other half; compared with the scalar pair and the full linear map fitted on the same half.
-> results/sysimg_headroom_nl.json"""
import glob, json, os
import numpy as np, xgboost as xgb
S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); FAMS = ("support", "local", "uniform", "flip"); out = {}
for p in sorted(glob.glob(f"{S}/ab_physd/*.npz"))[::4]:
    z = np.load(p); m = z["active"]; r = z["r"][:, m].astype(np.float64); n = len(r); pr = np.random.default_rng(0).permutation(n); tr, te = pr[: n // 2], pr[n // 2:]; sse = dict(scalar=0., matrix=0., trees=0., trees_res=0.); sst = 0.
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); sst += (t[te] ** 2).sum(); X = np.concatenate([r, c], 1)
        A = np.array([[(r[tr] ** 2).sum(), (r[tr] * c[tr]).sum()], [(r[tr] * c[tr]).sum(), (c[tr] ** 2).sum()]]); b = np.array([(r[tr] * t[tr]).sum(), (c[tr] * t[tr]).sum()]); a_, b_ = np.linalg.solve(A + 1e-12 * np.eye(2), b); lin = a_ * r + b_ * c; sse["scalar"] += ((t - lin)[te] ** 2).sum()
        G = X[tr].T @ X[tr]; W = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), X[tr].T @ t[tr]); sse["matrix"] += ((t[te] - X[te] @ W) ** 2).sum()
        for d in range(r.shape[1]):
            q = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8)
            sse["trees"] += ((t[te, d] - xgb.XGBRegressor(**q).fit(X[tr], t[tr, d]).predict(X[te])) ** 2).sum()
            sse["trees_res"] += ((t[te, d] - lin[te, d] - xgb.XGBRegressor(**q).fit(X[tr], (t - lin)[tr, d]).predict(X[te])) ** 2).sum()
    out[os.path.basename(p)[:-4]] = {k: float(1 - v / sst) for k, v in sse.items()}; print(os.path.basename(p)[:-4], {k: round(v, 3) for k, v in out[os.path.basename(p)[:-4]].items()}, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/sysimg_headroom_nl.json"), "w")); K = ("scalar", "matrix", "trees", "trees_res"); M = np.array([[v[k] for k in K] for v in out.values()])
print(len(out), "systems; medians", dict(zip(K, np.round(np.median(M, 0), 3))), "| trees_res > scalar on", int((M[:, 3] > M[:, 1 - 1]).sum()), "median diff %.3f" % np.median(M[:, 3] - M[:, 0]))
