"""A97: target twins on the CWM benchmarks (readout space), with the prior trained on the image population only (340 systems,
system-level inputs; the benchmark contributes nothing to the prior).  Half of the benchmark queries are the test half; k query
events drawn from the other half are the twins.  Constants (alpha, beta) from the twins alone, and shrunk toward the prior's
energy-weighted mean coefficients (K1 = 3; the rule of scripts/sysimg_main.py).  20 draws; mean R2 and share of draws above
residual reuse.  -> results/cwm_fewshot.jsonl
usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 python scripts/cwm_fewshot.py"""
import glob, json, os
import numpy as np
os.environ["REP"] = "0"; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cwm_prior_mix.py")).read(); a = src.index("for sp, ab in"); exec(src[:a]); body = src[a:]; b = body.index("    for tgt in ENVS:"); KS = (3, 10, 30, 100, 300); K1 = 3.0
ns = None; sp, ab = "phys", "ab_physd"; exec("if 1:\n" + "\n".join("    " + l for l in body[:b].split("\n")[1:]))      # population + benchmark features for the readout space
M = ns["fit"](img, "ab")
for p in DUMPS:
    X, g, N, W, V = B[p]; al, be = np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5); per = len(X) // N; q = np.repeat(np.arange(N), per); res = {}
    r2 = lambda a_, b_, m: 1 - float((g["tt"] - 2 * a_ * g["rt"] - 2 * b_ * g["ct"] + a_ ** 2 * g["rr"] + b_ ** 2 * g["cc"] + 2 * a_ * b_ * g["rc"])[m].sum() / g["tt"][m].sum())
    for s in range(20):
        rng = np.random.default_rng(100 + s); pq = rng.permutation(N); te = np.isin(q, pq[: N // 2]); pool = rng.permutation(np.flatnonzero(~te)); th0 = np.array([(al[pool] * g["rr"][pool]).sum() / g["rr"][pool].sum(), (be[pool] * g["cc"][pool]).sum() / g["cc"][pool].sum()])
        o = dict(reuse=r2(1, 1, te), model=r2(0, 1, te), prior=r2(al, be, te))
        for k in KS:
            i = pool[:k]; A = np.array([[g["rr"][i].sum(), g["rc"][i].sum()], [g["rc"][i].sum(), g["cc"][i].sum()]]); bb = np.array([g["rt"][i].sum(), g["ct"][i].sum()]); t_ = np.linalg.solve(A + 1e-12 * np.eye(2), bb); o[f"twins{k}"] = r2(t_[0], t_[1], te)
            Lm = np.diag(np.diag(A)) * K1 / k; e_ = np.linalg.solve(A + Lm + 1e-12 * np.eye(2), bb + Lm @ th0); o[f"prior+{k}"] = r2(e_[0], e_[1], te)
            L1 = np.diag(np.diag(A)) * K1 / k; e1 = np.linalg.solve(A + L1 + 1e-12 * np.eye(2), bb + L1 @ np.ones(2)); o[f"reuse+{k}"] = r2(e1[0], e1[1], te)
        for k_, v in o.items(): res.setdefault(k_, []).append(v)
    out = dict(exp="cwm_fewshot", dump=os.path.basename(p)[:-4], mean={k_: float(np.mean(v)) for k_, v in res.items()}, above_reuse={k_: float(np.mean(np.array(v) > np.array(res["reuse"]))) for k_, v in res.items()})
    open(os.path.join(ns["ROOT"], "results/cwm_fewshot.jsonl"), "a").write(json.dumps(out) + "\n"); m = out["mean"]; w = out["above_reuse"]
    print(f"{out['dump'][:-12]:15s} reuse {m['reuse']:.3f} prior {m['prior']:.3f} | " + " | ".join(f"k={k}: tw {m[f'twins{k}']:.3f}({w[f'twins{k}']:.0%}) pr+ {m[f'prior+{k}']:.3f}({w[f'prior+{k}']:.0%}) rr+ {m[f'reuse+{k}']:.3f}({w[f'reuse+{k}']:.0%})" for k in KS), flush=True)
