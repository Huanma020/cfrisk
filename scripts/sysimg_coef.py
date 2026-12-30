"""A93: per system and family, best constants and the constants predicted by TwinPrior (five task folds), and target twins
with k = 10, 30, 100, 300, for the figures of the CWM population. VER=physd|feat|state -> results/sysimg_coef_<VER>.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sysimg_main as sm
VER = os.environ.get("VER", "physd"); base, ab = dict(feat=(sm.S, "ab_feat"), physd=(sm.S, "ab_physd"), state=(sm.S + "/state", "ab"))[VER]
ns = sm.pop(base, "data/systems_img.json", ab); ids, SP, FAMS = ns["ids"], ns["SP"], sm.FAMS; tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); out = {}
for v in range(5):
    tgt = [i for i in ids if tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v)]; F = sm.fit_all(ns, [i for i in ids if i not in tgt])
    for i in tgt:
        o = dict(task=SP[i]["task"], few=sm.extra(ns, i, F, KS=(10, 30, 100, 300)), pooled=ns["one"](i, F[:5]))
        for f in FAMS:
            d = ns["ALL"][i]["fam"][f]; al, be = ns["pab"](F[0], d["X"]); th = np.linalg.solve(np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]) + 1e-12 * np.eye(2), np.array([d["rt"].sum(), d["ct"].sum()]))
            o[f] = dict(a_star=float(th[0]), b_star=float(th[1]), a_prior=float(np.average(al, weights=d["rr"])), b_prior=float(np.average(be, weights=d["cc"])))
        out[i] = o
    print("fold", v, len(tgt), flush=True)
json.dump(out, open(os.path.join(sm.ROOT, f"results/sysimg_coef_{VER}{os.environ.get('SUF', '')}.json"), "w"))
for f in FAMS: print(f, "alpha* q10/50/90", np.round(np.quantile([out[i][f]["a_star"] for i in out], [.1, .5, .9]), 2), "beta*", np.round(np.quantile([out[i][f]["b_star"] for i in out], [.1, .5, .9]), 2), "corr a", round(float(np.corrcoef([out[i][f]["a_star"] for i in out], [out[i][f]["a_prior"] for i in out])[0, 1]), 2), "corr b", round(float(np.corrcoef([out[i][f]["b_star"] for i in out], [out[i][f]["b_prior"] for i in out])[0, 1]), 2))
