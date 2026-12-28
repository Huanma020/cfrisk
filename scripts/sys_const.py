"""A84b: 'two global constants' baseline on the population. Per family, (alpha, beta) fitted by pooled least squares on the
source systems (each system weighted by 1/mean|t|^2), applied unchanged to every target system. Splits: five task folds and
the behaviour values. Also a per-family global beta with alpha = 1. -> results/sys_const.json"""
import json, os, sys
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def gather(src):")])
G = {i: {f: {k: float(ALL[i]["fam"][f][k].sum()) for k in ["rr", "cc", "rc", "rt", "ct", "tt"]} for f in FAMS} for i in ids}
def r2(i, th): return 1 - sum(G[i][f]["tt"] - 2 * th[f][0] * G[i][f]["rt"] - 2 * th[f][1] * G[i][f]["ct"] + th[f][0] ** 2 * G[i][f]["rr"] + th[f][1] ** 2 * G[i][f]["cc"] + 2 * th[f][0] * th[f][1] * G[i][f]["rc"] for f in FAMS) / sum(G[i][f]["tt"] for f in FAMS)
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); out = {}
for ax, vals in (("taskfold", range(5)), ("behaviour", sorted({SP[i]["behaviour"] for i in ids}))):
    per = {}
    for v in vals:
        tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; src = [i for i in ids if i not in tgt]; th2, th1 = {}, {}
        for f in FAMS:
            w = {i: 1.0 / G[i][f]["tt"] for i in src}; S = lambda k: sum(w[i] * G[i][f][k] for i in src); th2[f] = np.linalg.solve(np.array([[S("rr"), S("rc")], [S("rc"), S("cc")]]), np.array([S("rt"), S("ct")])); th1[f] = np.array([1.0, (S("ct") - S("rc")) / S("cc")])
        for i in tgt: per[i] = dict(rr=r2(i, {f: (1, 1) for f in FAMS}), const2=r2(i, th2), const1=r2(i, th1))
        print(ax, v, {f: np.round(th2[f], 2).tolist() for f in FAMS}, flush=True)
    out[ax] = per; print(ax, "median", {k: round(float(np.median([per[i][k] for i in per])), 3) for k in ["rr", "const2", "const1"]}, "const2>rr", sum(per[i]["const2"] > per[i]["rr"] for i in per), len(per))
    for b in sorted({SP[i]["behaviour"] for i in ids}): print("   behaviour", b, {k: round(float(np.median([per[i][k] for i in per if SP[i]["behaviour"] == b])), 3) for k in ["rr", "const2", "const1"]})
json.dump(out, open(os.path.join(ROOT, "results/sys_const.json"), "w"))
C = json.load(open(os.path.join(ROOT, "results/sys_coef.json")))["res"]
for ax in out:
    pool = lambda i, k: float(np.sum([C[ax][i][f][k] * C[ax][i][f]["sst"] for f in FAMS]) / np.sum([C[ax][i][f]["sst"] for f in FAMS])); ii = sorted(out[ax])
    print(ax, "prior median", round(float(np.median([pool(i, "r2_prior") for i in ii])), 3), "prior>const2", sum(pool(i, "r2_prior") > out[ax][i]["const2"] for i in ii), len(ii), {b: (round(float(np.median([pool(i, "r2_prior") for i in ii if SP[i]["behaviour"] == b])), 3), sum(pool(i, "r2_prior") > out[ax][i]["const2"] for i in ii if SP[i]["behaviour"] == b), sum(SP[i]["behaviour"] == b for i in ii)) for b in ["low", "mixed", "high", "rand"]})
