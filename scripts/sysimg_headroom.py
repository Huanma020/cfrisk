"""A100 (diagnostic, development systems): how much is left above two scalar coefficients per family?
Per system and family, on a random half of the queries fit and on the other half score (R2 pooled over families):
  scalar   : one (alpha, beta) per family                         (the "best constants" reference of the paper)
  percoord : one (alpha_d, beta_d) per active coordinate and family
  matrix   : full linear map t ~ A r + B c per family (ridge 1e-3 of the trace)
  reuse    : (1, 1)
env SYSIMG, AB (default ab_physd).  -> results/sysimg_headroom.json"""
import glob, json, os, sys
import numpy as np
S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); AB = os.environ.get("AB", "ab_physd"); FAMS = ("support", "local", "uniform", "flip"); out = {}
for p in sorted(glob.glob(f"{S}/{AB}/*.npz")):
    z = np.load(p); m = z["active"]; r = z["r"][:, m].astype(np.float64); n = len(r); pr = np.random.default_rng(0).permutation(n); tr, te = pr[: n // 2], pr[n // 2:]; sse = dict(reuse=0., scalar=0., percoord=0., matrix=0.); sst = 0.
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); sst += (t[te] ** 2).sum(); sse["reuse"] += ((t - r - c)[te] ** 2).sum()
        A = np.array([[(r[tr] ** 2).sum(), (r[tr] * c[tr]).sum()], [(r[tr] * c[tr]).sum(), (c[tr] ** 2).sum()]]); b = np.array([(r[tr] * t[tr]).sum(), (c[tr] * t[tr]).sum()]); a_, b_ = np.linalg.solve(A + 1e-12 * np.eye(2), b); sse["scalar"] += ((t - a_ * r - b_ * c)[te] ** 2).sum()
        for d in range(r.shape[1]):
            X = np.stack([r[:, d], c[:, d]], 1); w = np.linalg.solve(X[tr].T @ X[tr] + 1e-12 * np.eye(2), X[tr].T @ t[tr, d]); sse["percoord"] += ((t[te, d] - X[te] @ w) ** 2).sum()
        X = np.concatenate([r, c], 1); G = X[tr].T @ X[tr]; W = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), X[tr].T @ t[tr]); sse["matrix"] += ((t[te] - X[te] @ W) ** 2).sum()
    out[os.path.basename(p)[:-4]] = {k: float(1 - v / sst) for k, v in sse.items()}
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"results/sysimg_headroom_{AB}.json"), "w")); K = ("reuse", "scalar", "percoord", "matrix"); M = np.array([[v[k] for k in K] for v in out.values()])
print(AB, len(out), "systems; medians", dict(zip(K, np.round(np.median(M, 0), 3))), "| percoord > scalar on", int((M[:, 2] > M[:, 1]).sum()), "median diff %.3f" % np.median(M[:, 2] - M[:, 1]), "| matrix > scalar on", int((M[:, 3] > M[:, 1]).sum()), "median diff %.3f" % np.median(M[:, 3] - M[:, 1]))
