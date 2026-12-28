"""A84: per-system coefficients for the figures. For the behaviour splits and the five task folds (every system is a
target once in each), store per (system, family): oracle constants (alpha*, beta*), the prior's constants (weighted means
of alpha0(x), beta0(x); no target twins), and state R2 of rr, oi, b0-free prior, oracle constants. -> results/sys_coef.json"""
import json, os, sys
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def fit(src):")])
def one(sid, M):
    o = {}
    for f in FAMS:
        d = ALL[sid]["fam"][f]; al, be = pab(M, d["X"]); sst = d["tt"].sum(); sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
        A = np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); th = np.linalg.solve(A + 1e-12 * np.eye(2), np.array([d["rt"].sum(), d["ct"].sum()])); p0 = [float((al * d["rr"]).sum() / d["rr"].sum()), float((be * d["cc"]).sum() / d["cc"].sum())]
        o[f] = dict(a_star=float(th[0]), b_star=float(th[1]), a_prior=p0[0], b_prior=p0[1], r2_rr=1 - sse(1, 1) / sst, r2_oi=1 - sse(0, 1) / sst, r2_prior=1 - sse(al, be) / sst, r2_const=1 - sse(p0[0], p0[1]) / sst, r2_oracle=1 - sse(th[0], th[1]) / sst, sst=float(sst))
    return o
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); res = {"behaviour": {}, "taskfold": {}}
for ax, vals in (("behaviour", sorted({SP[i]["behaviour"] for i in ids})), ("taskfold", range(5))):
    for v in vals:
        tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; src = [i for i in ids if i not in tgt]; M = fit_mean(*gather(src))
        for i in tgt: res[ax][i] = one(i, M)
        print(ax, v, len(tgt), "median r2 rr/prior/oracle", *[round(float(np.median([np.sum([res[ax][i][f][k] * res[ax][i][f]["sst"] for f in FAMS]) / np.sum([res[ax][i][f]["sst"] for f in FAMS]) for i in tgt])), 3) for k in ("r2_rr", "r2_prior", "r2_oracle")], flush=True)
json.dump(dict(spec={i: SP[i] for i in ids}, res=res), open(os.path.join(ROOT, "results/sys_coef.json"), "w"))
