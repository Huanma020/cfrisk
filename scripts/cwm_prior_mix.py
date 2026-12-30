"""A97 (post hoc, exploratory): does the image-trained TwinPrior reach residual reuse on a CWM benchmark when the sources
also contain benchmark-like systems of OTHER environments?  Sources = image population (as scripts/cwm_prior_img.py, with
system-level inputs) + the benchmark dumps of the other environments (hand / fetch / cup; every variant), each added REP
times (600 sampled query events each time).  The target environment contributes no source rows (leave one environment out).
env SYSIMG, REP (0 = image population only), ONLYBM=1 (benchmark sources only).  -> results/cwm_prior_mix.jsonl
usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 REP=20 python scripts/cwm_prior_mix.py"""
import glob, json, os, sys
import numpy as np
assert os.environ.get("CTX") == "1" and os.environ.get("CLIP") == "1" and os.environ.get("CTXSEL") == "nn_logged_med,nn_logged_q90"
here = os.path.dirname(os.path.abspath(__file__)); src_ = open(os.path.join(here, "sys_eval.py")).read(); src_ = src_[:src_.index("def r2s(")]; S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg"); REP = int(os.environ.get("REP", 20)); ONLY = os.environ.get("ONLYBM") == "1"
DUMPS = sorted(glob.glob(os.path.expanduser("~/cfrisk_data/cwm/ab/*_dinov2s_cls.npz"))); env_of = lambda p: os.path.basename(p).split("_")[0]; ENVS = sorted({env_of(p) for p in DUMPS})
def bench(p, sp):
    z = dict(np.load(p)); N, E, K1 = z["feat_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1)
    g = {k: z[f"{sp}_{k}"].reshape(-1).astype(np.float64) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    X = np.concatenate([X, np.tile(np.nanmedian(X[:, :6], 0), (len(X), 1))], 1); return X, g, N, z["W"], float(z[f"{sp}_var"])
for sp, ab in (("phys", "ab_physd"), ("feat", "ab_feat")):
    s = src_.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(S)).replace('"data/systems_stage1.json"', '"data/systems_img.json"').replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab); assert s != src_
    ns = {"__file__": os.path.join(here, "sys_eval.py"), "__name__": "pop"}; exec(s, ns); ALL = ns["ALL"]
    for L in ALL.values():
        for d in L: d["X"] = np.nan_to_num(d["X"], nan=np.nan, posinf=1e6, neginf=-1e6); d["X"] = np.concatenate([d["X"], np.tile(np.nanmedian(d["X"][:, :6], 0).astype(np.float32), (len(d["X"]), 1))], 1)
    img = [] if ONLY else list(ns["ids"]); B = {p: bench(p, sp) for p in DUMPS}
    for p in DUMPS:
        X, g, *_ = B[p]
        for k in range(REP): ALL[f"bm:{os.path.basename(p)}#{k}"] = [dict(X=X, **g)]
    for tgt in ENVS:
        src = img + [f"bm:{os.path.basename(p)}#{k}" for p in DUMPS if env_of(p) != tgt for k in range(REP)]; M = ns["fit"](src, "ab")
        for p in DUMPS:
            if env_of(p) != tgt: continue
            X, g, N, W, V = B[p]; al, be = np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5); s_ = lambda a, b: (g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]).reshape(N, -1).sum(1)
            T = g["tt"].reshape(N, -1).sum(1); e = dict(model=s_(0, 1), reuse=s_(1, 1), prior=s_(al, be)); ci = np.quantile([(w @ (e["reuse"] - e["prior"])) / (w @ T) for w in W], [.025, .975]).tolist()
            out = dict(exp="cwm_prior_mix", rep=REP, only_bm=ONLY, dump=os.path.basename(p)[:-4], space=sp, n_img=len(img), n_bm_src=sum(env_of(q) != tgt for q in DUMPS), R2_t={k: float(1 - v.sum() / T.sum()) for k, v in e.items()}, prior_minus_reuse_R2t_ci=ci, alpha_mean=float(np.mean(al)), beta_mean=float(np.mean(be)))
            open(os.path.join(ns["ROOT"], "results/cwm_prior_mix.jsonl"), "a").write(json.dumps(out) + "\n"); print(f"{sp} rep {REP} {out['dump'][:-12]:16s} model {out['R2_t']['model']:.3f} reuse {out['R2_t']['reuse']:.3f} prior {out['R2_t']['prior']:.3f}  a {out['alpha_mean']:.2f} b {out['beta_mean']:.2f}", flush=True)
