"""A110 (reanalysis of the 340 development image systems, unseen tasks, five folds; readout coordinates):
 (1) simpler rules: two constants fitted on the source systems with the target's block length; the same trees with the eight
     system-level inputs only (one prediction per system and family, no per-query input); the full prior's coefficients averaged
     per system and family (energy-weighted);
 (2) number of source systems: sources subsampled to K systems (three draws), TwinPrior and two constants.
env SYSIMG.  -> results/sysimg_simple.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); DEV = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); os.environ["SYSIMG"] = DEV; os.environ["SYSCTX"] = "1"
import sysimg_main as sm
FAMS = ("support", "local", "uniform", "flip"); nd = sm.pop(DEV, "data/systems_img.json", "ab_physd"); ALL, SP, dev = nd["ALL"], nd["SP"], list(nd["ids"]); cl = lambda v: np.clip(v, 0, 1.5); SYS = slice(10, 18)
tk = sorted({SP[i]["task"] for i in dev}); perm = np.random.default_rng(5).permutation(len(tk)); FOLD = {tk[perm[k]]: k % 5 for k in range(len(tk))}
def consts(src):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in src:
        for f in FAMS: d = ALL[i]["fam"][f]; w = 1.0 / (d["tt"].mean() + 1e-9); A += w * np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); b += w * np.array([d["rt"].sum(), d["ct"].sum()])
    return np.linalg.solve(A, b)
def score(i, rule):      # rule(d) -> (alpha, beta) arrays or scalars
    sse = sst = 0.0
    for f in FAMS: d = ALL[i]["fam"][f]; a_, b_ = rule(d); sse += float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum()); sst += float(d["tt"].sum())
    return 1 - sse / sst
def fitp(src, cols=slice(None)):
    X, g = nd["gather"](src); ma, mb = nd["fit_mean"](X[:, cols], g); return lambda d: (cl(ma.predict(d["X"][:, cols])), cl(mb.predict(d["X"][:, cols])))
def avg(rule):
    def r(d): a_, b_ = rule(d); return float((a_ * d["rr"]).sum() / d["rr"].sum()), float((b_ * d["cc"]).sum() / d["cc"].sum())
    return r
R = {k: {} for k in ("rr", "const", "const_H", "sysonly", "full", "full_avg")}; KS = (17, 34, 68, 136); KC = {f"{m}_{K}_{s}": {} for m in ("full", "const") for K in KS for s in range(3)}
for v in range(5):
    tgt = [i for i in dev if FOLD[SP[i]["task"]] == v]; src = [i for i in dev if FOLD[SP[i]["task"]] != v]; full = fitp(src); so = fitp(src, SYS); th = consts(src); thH = {h: consts([i for i in src if SP[i]["H"] == h]) for h in sorted({SP[i]["H"] for i in dev})}
    for i in tgt: R["rr"][i] = score(i, lambda d: (1.0, 1.0)); R["const"][i] = score(i, lambda d: tuple(th)); R["const_H"][i] = score(i, lambda d: tuple(thH[SP[i]["H"]])); R["sysonly"][i] = score(i, so); R["full"][i] = score(i, full); R["full_avg"][i] = score(i, avg(full))
    for K in KS:
        for s in range(3):
            sub = list(np.random.default_rng(100 * K + 10 * s + v).choice(src, K, replace=False)); fk = fitp(sub); tk_ = consts(sub)
            for i in tgt: KC[f"full_{K}_{s}"][i] = score(i, fk); KC[f"const_{K}_{s}"][i] = score(i, lambda d: tuple(tk_))
    print("fold", v, "done", flush=True)
T = sorted(R["rr"]); A = {k: np.array([R[k][i] for i in T]) for k in R}; OUT = dict(rules={}, K={})
for k in A: OUT["rules"][k] = dict(median=float(np.median(A[k])), above_reuse=int((A[k] > A["rr"]).sum()), full_above=int((A["full"] > A[k]).sum()), full_minus=float(np.median(A["full"] - A[k]))); print(f"{k:9s} median {OUT['rules'][k]['median']:.3f} above reuse {OUT['rules'][k]['above_reuse']:3d} | full above it on {OUT['rules'][k]['full_above']:3d}, median diff {OUT['rules'][k]['full_minus']:+.3f}")
for K in KS:
    for m in ("full", "const"):
        v_ = [np.array([KC[f"{m}_{K}_{s}"][i] for i in T]) for s in range(3)]; OUT["K"][f"{m}_{K}"] = dict(median=[float(np.median(x)) for x in v_], above_reuse=[int((x > A["rr"]).sum()) for x in v_]); print(f"K={K:3d} {m:5s} median {np.mean([np.median(x) for x in v_]):.3f} (draws {[round(float(np.median(x)), 3) for x in v_]}) above reuse {[int((x > A['rr']).sum()) for x in v_]}")
json.dump(dict(summary=OUT, per_sys=R), open(f"{ROOT}/results/sysimg_simple.json", "w"))
