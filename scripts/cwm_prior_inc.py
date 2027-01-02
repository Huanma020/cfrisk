"""A119: the prior trained on the development image systems IN PHYSICAL INCREMENTS (base DEV, ab_inc; all systems, SYSCTX=1)
applied zero-shot to the published benchmarks scored in physical increments (dumps of scripts/cwm_ab_inc.py, space `inc`).
Also the map with the eight system-level inputs only.  Inputs built as in scripts/cwm_prior_img.py.
usage: DEV=/var/tmp/cfrisk/devinc python scripts/cwm_prior_inc.py DUMP.npz ...  -> results/cwm_prior_inc.jsonl"""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
DEV = os.environ["DEV"]; nd = sm.pop(DEV, "data/systems_img.json", "ab_inc"); ids = sorted(nd["ALL"]); X, g = nd["gather"](ids); M = nd["fit_mean"](X, g); S8 = slice(10, 18); M8 = nd["fit_mean"](X[:, S8], g); print(len(ids), "source systems", flush=True)
Xs = np.array([np.nanmedian(nd["ALL"][i]["fam"]["uniform"]["X"][:, 12:18], 0) for i in ids]); lo, hi = Xs.min(0), Xs.max(0)
for p in sys.argv[1:]:
    z = dict(np.load(p)); sp = "inc"; N, E, K1 = z[f"{sp}_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); W = z["W"]
    g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    med = np.nanmedian(X[:, :6], 0); X = np.concatenate([X, np.tile(med, (len(X), 1))], 1); s_ = lambda a, b: (g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]).reshape(N, -1).sum(1)
    al, be = np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5); a8, b8 = np.clip(M8[0].predict(X[:, S8]), 0, 1.5), np.clip(M8[1].predict(X[:, S8]), 0, 1.5)
    T = g["tt"].reshape(N, -1).sum(1); e = dict(model=s_(0, 1), reuse=s_(1, 1), prior=s_(al, be), sys8=s_(a8, b8)); ci = lambda k: np.quantile([(w @ (e["reuse"] - e[k])) / (w @ T) for w in W], [.025, .975]).tolist()
    out = dict(exp="cwm_prior_inc", dump=os.path.basename(p)[:-4], n_src=len(ids), R2={k: float(1 - v.sum() / T.sum()) for k, v in e.items()}, prior_minus_reuse_ci=ci("prior"), sys8_minus_reuse_ci=ci("sys8"), alpha_mean=float(al.mean()), beta_mean=float(be.mean()), alpha8=float(a8.mean()), beta8=float(b8.mean()), medians=med.tolist(), src_min=lo.tolist(), src_max=hi.tolist(), outside=[bool(m < l or m > h) for m, l, h in zip(med, lo, hi)])
    open(f"{ROOT}/results/cwm_prior_inc.jsonl", "a").write(json.dumps(out) + "\n"); print(out["dump"][:14].ljust(14), " ".join(f"{k} {v:.3f}" for k, v in out["R2"].items()), f"| a {out['alpha_mean']:.2f} b {out['beta_mean']:.2f} | a8 {out['alpha8']:.2f} b8 {out['beta8']:.2f} | outside source range: {sum(out['outside'])} of 6", flush=True)
