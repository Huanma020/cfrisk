"""A94 diagnostic: how good is the predicted action effect c against the true effect (twin minus logged outcome), per system,
for image world models (physd, feat) and state MLP ensembles on the same data. usage: python scripts/sysimg_diag_effect.py"""
import json, os, sys, glob
import numpy as np
B = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg240"); FAMS = ("support", "local", "uniform", "flip"); out = {}
for ver, dr in (("physd", f"{B}/ab_physd"), ("feat", f"{B}/ab_feat"), ("state", f"{B}/state/ab")):
    rows = []
    for p in sorted(glob.glob(f"{dr}/*.npz")):
        D = np.load(p); rec = dict(id=os.path.basename(p)[:-4]); act = D["active"] if "active" in D else slice(None)
        for f in FAMS:
            r = D["r"].astype(np.float64); c = D[f"c_{f}"].astype(np.float64); t = D[f"t_{f}"].astype(np.float64)
            if r.shape[1] != c.shape[1]: r = r[:, act]
            e = t - r; b = (c * e).sum() / max((c * c).sum(), 1e-12)
            rec[f] = dict(r2_b1=float(1 - ((e - c) ** 2).sum() / (e * e).sum()), r2_best=float(1 - ((e - b * c) ** 2).sum() / (e * e).sum()), beta=float(b),
                          corr=float((c * e).sum() / np.sqrt((c * c).sum() * (e * e).sum() + 1e-12)), eff_over_r=float(np.sqrt((e * e).mean() / (r * r).mean())), c_over_e=float(np.sqrt((c * c).mean() / (e * e).mean())))
        rows.append(rec)
    out[ver] = rows; print(ver, len(rows))
    for f in FAMS:
        print(f"  {f:8s}", " ".join(f"{k} {np.median([x[f][k] for x in rows]):+.3f}" for k in ("r2_b1", "r2_best", "beta", "corr", "eff_over_r", "c_over_e")))
json.dump(out, open("results/sysimg_diag_effect.json", "w"))
