"""A95: TwinPrior trained on the IMAGE population (data/systems_img.json; readout coordinates for the benchmarks' `phys` space,
DINOv2 features for `feat`), applied zero-shot to the CWM benchmark dumps of scripts/cwm_ab.py. Otherwise scripts/cwm_prior.py.
env SYSIMG (base of the image dumps), SUBSET (optional python expression on a spec `s`, e.g. "s['H']>=8"), NAME (label).
usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 python scripts/cwm_prior_img.py DUMP.npz ...  -> results/cwm_prior_img.jsonl"""
import json, os, sys
import numpy as np
assert os.environ.get("CTX") == "1" and os.environ.get("CLIP") == "1" and os.environ.get("CTXSEL") == "nn_logged_med,nn_logged_q90"
here = os.path.dirname(os.path.abspath(__file__)); src_ = open(os.path.join(here, "sys_eval.py")).read(); src_ = src_[:src_.index("def r2s(")]; S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg"); SUB = os.environ.get("SUBSET", "True"); SC = os.environ.get("SYSCTX", "0") == "1"
MODELS = {}
for sp, ab in (("feat", "ab_feat"), ("phys", "ab_physd")):
    s = src_.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(S)).replace('"data/systems_stage1.json"', '"data/systems_img.json"').replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab); assert s != src_
    ns = {"__file__": os.path.join(here, "sys_eval.py"), "__name__": "pop"}; exec(s, ns); nbad = 0
    for sid_, L in ns["ALL"].items():      # float16 dumps: an overflowed ensemble spread is stored as inf, which the trees reject; cap it (order is all the trees use)
        for d in L: nbad += int(np.isinf(d["X"]).any(1).sum()); d["X"] = np.nan_to_num(d["X"], nan=np.nan, posinf=1e6, neginf=-1e6)
    if SC:      # A96 system-level context, as scripts/sysimg_main.py (medians of the six scale inputs over the system's queries of a family)
        for L in ns["ALL"].values():
            for d in L: d["X"] = np.concatenate([d["X"], np.tile(np.nanmedian(d["X"][:, :6], 0).astype(np.float32), (len(d["X"]), 1))], 1)
    print(sp, "queries with a capped input", nbad, flush=True); ids = [i for i in ns["ids"] if eval(SUB, {"s": ns["SP"][i]})]; MODELS[sp] = (ns["fit"](ids, "ab"), len(ids), ns["ROOT"]); print(sp, "source systems", len(ids), flush=True)
for p in sys.argv[1:]:
    z = dict(np.load(p)); N, E, K1 = z["feat_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); W = z["W"]
    for sp in ("feat", "phys"):
        M, nsrc, ROOT = MODELS[sp]
        g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
        X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
        if SC: X = np.concatenate([X, np.tile(np.nanmedian(X[:, :6], 0), (len(X), 1))], 1)
        al, be = np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5); s_ = lambda a, b: (g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]).reshape(N, -1).sum(1)
        T = g["tt"].reshape(N, -1).sum(1); e = dict(model=s_(0, 1), reuse=s_(1, 1), prior=s_(al, be)); V = float(z[f"{sp}_var"]); ci = np.quantile([(w @ (e["reuse"] - e["prior"])) / (w @ T) for w in W], [.025, .975]).tolist()
        out = dict(exp="cwm_prior_img", sysctx=SC, name=os.environ.get("NAME", ""), subset=SUB, dump=os.path.basename(p)[:-4], space=sp, n_src=nsrc, R2_t={k: float(1 - v.sum() / T.sum()) for k, v in e.items()}, R2_cf={k: float(1 - v.sum() / V) for k, v in e.items()}, prior_minus_reuse_R2t_ci=ci, alpha_mean=float(np.mean(al)), beta_mean=float(np.mean(be)))
        open(os.path.join(ROOT, "results/cwm_prior_img.jsonl"), "a").write(json.dumps(out) + "\n"); print(json.dumps(out), flush=True)
