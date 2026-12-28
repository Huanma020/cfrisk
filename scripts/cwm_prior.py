"""A89 step B: TwinPrior trained on the 240 Meta-World systems, applied zero-shot to the CWM dumps of scripts/cwm_ab.py.
Same learner, inputs (v3: coverage context) and clipping as scripts/sys_eval.py (A80). ~/envs/cfrisk-gbdt, GPU.
usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 python scripts/cwm_prior.py DUMP.npz ...  -> results/cwm_prior.jsonl"""
import json, os, sys
import numpy as np
assert os.environ.get("CTX") == "1" and os.environ.get("CLIP") == "1" and os.environ.get("CTXSEL") == "nn_logged_med,nn_logged_q90"
here = os.path.dirname(os.path.abspath(__file__)); src_ = open(os.path.join(here, "sys_eval.py")).read(); __file__ = os.path.join(here, "sys_eval.py"); exec(src_[:src_.index("def r2s(")])
M = fit(ids, "ab"); SX = np.concatenate([d["X"] for i in ids for d in ALL[i] if d["fam"] == "uniform"]); lo, hi = np.quantile(SX, [.005, .995], 0)
names = ["log_nc", "log_nr", "log_ec", "log_ea", "log_ec_nc", "log_nr_nc", "cos", "adist", "nn_q", "nn_logged", "nn_med", "nn_q90"]
for p in sys.argv[1:]:
    z = dict(np.load(p)); N, E, K1 = z["feat_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); W = z["W"]
    for sp in ("feat", "phys"):
        g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
        X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
        al, be = np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5); s = lambda a, b: (g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]).reshape(N, -1).sum(1)
        T = g["tt"].reshape(N, -1).sum(1); e = dict(model=s(0, 1), reuse=s(1, 1), prior=s(al, be)); V = float(z[f"{sp}_var"]); ci = np.quantile([(w @ (e["reuse"] - e["prior"])) / (w @ T) for w in W], [.025, .975]).tolist()
        out = dict(exp="cwm_prior", dump=os.path.basename(p)[:-4], space=sp, n_src=len(ids), R2_t={k: float(1 - v.sum() / T.sum()) for k, v in e.items()}, R2_cf={k: float(1 - v.sum() / V) for k, v in e.items()}, prior_minus_reuse_R2t_ci=ci, alpha_mean=float(np.average(al, weights=g["rr"])), beta_mean=float(np.average(be, weights=g["cc"])), outside_source_range={n: round(float(((X[:, j] < lo[j]) | (X[:, j] > hi[j])).mean()), 3) for j, n in enumerate(names)})
        open(os.path.join(ROOT, "results/cwm_prior.jsonl"), "a").write(json.dumps(out) + "\n"); print(json.dumps(out), flush=True)
