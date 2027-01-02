"""A119b: widening the sources.  Physical increments.  For each benchmark simulator (hand, fetch, cup) the prior is trained on the
development image systems plus the benchmark datasets of the OTHER two simulators (each dataset counts as one system; its uniform
alternatives fill the four query families), and applied to every dataset of the held-out simulator.  Also: only the other simulators'
clean datasets added (CLEAN=1).  Post hoc with respect to the benchmarks (their results were known).
usage: DEV=/var/tmp/cfrisk/devinc python scripts/cwm_prior_inc_loso.py  -> results/cwm_prior_inc.jsonl (exp cwm_prior_inc_loso)"""
import json, os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
DEV = os.environ["DEV"]; nd = sm.pop(DEV, "data/systems_img.json", "ab_inc"); ids = sorted(nd["ALL"]); S8 = slice(10, 18); B = {}; CLEAN = os.environ.get("CLEAN") == "1"
for p in sorted(glob.glob("/var/tmp/cfrisk/cwm/outputs/ab_inc/*.npz")):
    z = dict(np.load(p)); sp = "inc"; N, E, K1 = z[f"{sp}_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); name = os.path.basename(p).replace("_dinov2s_cls.npz", "")
    g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    X = np.concatenate([X, np.tile(np.nanmedian(X[:, :6], 0), (len(X), 1))], 1); B[name] = dict(X=X, g=g, N=N, W=z["W"], D=D)
    nd["ALL"]["cwm_" + name] = dict(D=D, fam={f: dict(X=X, **g) for f in sm.FAMS})
sim = lambda n: n.split("_")[0]
for tgt in ("hand", "fetch", "cup"):
    add = ["cwm_" + n for n in B if sim(n) != tgt and (not CLEAN or "_" not in n)]; X, g = nd["gather"](ids + add); M = nd["fit_mean"](X, g); M8 = nd["fit_mean"](X[:, S8], g)
    for n in B:
        if sim(n) != tgt: continue
        b = B[n]; g_ = b["g"]; N = b["N"]; s_ = lambda a, c: (g_["tt"] - 2 * a * g_["rt"] - 2 * c * g_["ct"] + a * a * g_["rr"] + c * c * g_["cc"] + 2 * a * c * g_["rc"]).reshape(N, -1).sum(1)
        al, be = np.clip(M[0].predict(b["X"]), 0, 1.5), np.clip(M[1].predict(b["X"]), 0, 1.5); a8, b8 = np.clip(M8[0].predict(b["X"][:, S8]), 0, 1.5), np.clip(M8[1].predict(b["X"][:, S8]), 0, 1.5)
        T = g_["tt"].reshape(N, -1).sum(1); e = dict(model=s_(0, 1), reuse=s_(1, 1), prior=s_(al, be), sys8=s_(a8, b8)); ci = lambda k: np.quantile([(w @ (e["reuse"] - e[k])) / (w @ T) for w in b["W"]], [.025, .975]).tolist()
        out = dict(exp="cwm_prior_inc_loso", clean_only=CLEAN, dump=n, added=add, R2={k: float(1 - v.sum() / T.sum()) for k, v in e.items()}, prior_minus_reuse_ci=ci("prior"), sys8_minus_reuse_ci=ci("sys8"), alpha_mean=float(al.mean()), beta_mean=float(be.mean()), alpha8=float(a8.mean()), beta8=float(b8.mean()))
        open(f"{ROOT}/results/cwm_prior_inc.jsonl", "a").write(json.dumps(out) + "\n"); print(n.ljust(14), f"+{len(add)}", " ".join(f"{k} {v:.3f}" for k, v in out["R2"].items()), f"| a {out['alpha_mean']:.2f} b {out['beta_mean']:.2f} | a8 {out['alpha8']:.2f} b8 {out['beta8']:.2f} | prior-reuse CI [{out['prior_minus_reuse_ci'][0]:+.3f},{out['prior_minus_reuse_ci'][1]:+.3f}]", flush=True)
