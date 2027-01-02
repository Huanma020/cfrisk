"""A118: comparators in any outcome definition (review round 1).  Unseen tasks, five task folds (tasks permuted with seed 0 as
scripts/sysimg_clean_inc.py).  Rows: residual reuse; two source constants; constants per block length; trees on the eight system-
level inputs only; learned alpha only / beta only; TwinPrior; and two log-only disagreement rules (no twins):
  dis_beta  : alpha = 1, beta = clip(1 - (e_c/|c|)^2, 0, 1) per query  (shrink the predicted effect by the ensemble's disagreement on it)
  dis_both  : also alpha = clip(1 - (e_a/|r|)^2, 0, 1)
env BASE (dump base), VER (ab_<VER>), SPECS (spec file), NAME.  -> results/inc_simple.json[NAME]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
BASE = os.environ["BASE"]; VER = os.environ.get("VER", "inc"); NAME = os.environ.get("NAME", VER); FAMS = sm.FAMS; nd = sm.pop(BASE, os.environ.get("SPECS", "data/systems_img.json"), "ab_" + VER); ALL, SP = nd["ALL"], nd["SP"]; ids = sorted(ALL)
cl = lambda v: np.clip(v, 0, 1.5); SYS = slice(12, 18); SYS8 = slice(10, 18); tasks = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}
def consts(src):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in src:
        for f in FAMS: d = ALL[i]["fam"][f]; w = 1.0 / (d["tt"].mean() + 1e-9); A += w * np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); b += w * np.array([d["rt"].sum(), d["ct"].sum()])
    return np.linalg.solve(A, b)
def score(i, rule):
    sse = sst = 0.0
    for f in FAMS: d = ALL[i]["fam"][f]; a_, b_ = rule(d); sse += float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum()); sst += float(d["tt"].sum())
    return 1 - sse / sst
def fitp(src, cols):
    X, g = nd["gather"](src); ma, mb = nd["fit_mean"](X[:, cols], g); return lambda d: (cl(ma.predict(d["X"][:, cols])), cl(mb.predict(d["X"][:, cols])))
dis_b = lambda d: (1.0, np.clip(1 - np.exp(2 * d["X"][:, 4].astype(np.float64)), 0, 1)); dis_ab = lambda d: (np.clip(1 - np.exp(2 * (d["X"][:, 3].astype(np.float64) - d["X"][:, 1])), 0, 1), dis_b(d)[1])
KEYS = ("oi", "rr", "dis_beta", "dis_both", "const", "const_H", "sys8", "alpha_only", "beta_only", "full", "oracle"); R = {k: {} for k in KEYS}
for v in range(5):
    tgt = [i for i in ids if FOLD[SP[i]["task"]] == v]; src = [i for i in ids if FOLD[SP[i]["task"]] != v]; F = sm.fit_all(nd, src); s8 = fitp(src, SYS8); th = consts(src); hs = sorted({SP[i]["H"] for i in ids}); thH = {h: consts([i for i in src if SP[i]["H"] == h]) for h in hs if any(SP[i]["H"] == h for i in src)}
    for i in tgt:
        o = nd["one"](i, F[:5]); R["oi"][i] = o["oi"]; R["rr"][i] = o["rr"]; R["alpha_only"][i] = o["alearn_b1"]; R["beta_only"][i] = o["a1_blearn"]; R["full"][i] = o["full"]; R["oracle"][i] = o["oracle"]
        R["const"][i] = score(i, lambda d: tuple(th)); R["const_H"][i] = score(i, lambda d: tuple(thH.get(SP[i]["H"], th))); R["sys8"][i] = score(i, s8); R["dis_beta"][i] = score(i, dis_b); R["dis_both"][i] = score(i, dis_ab)
    print("fold", v, flush=True)
A = {k: np.array([R[k][i] for i in ids]) for k in KEYS}; H = np.array([SP[i]["H"] for i in ids]); SUM = {}
def rep(name, m):
    print(f"--- {NAME} {name}: n={int(m.sum())}"); SUM[name] = {}
    for k in KEYS: SUM[name][k] = dict(n=int(m.sum()), median=float(np.median(A[k][m])), above_reuse=int((A[k][m] > A["rr"][m]).sum()), full_above=int((A["full"][m] > A[k][m]).sum()), full_minus=float(np.median((A["full"] - A[k])[m])), sys8_above=int((A["sys8"][m] > A[k][m]).sum())); s = SUM[name][k]; print(f"{k:10s} median {s['median']:+.3f} above reuse {s['above_reuse']:3d} | prior above it {s['full_above']:3d} (median diff {s['full_minus']:+.3f}) | system-inputs-only above it {s['sys8_above']:3d}")
rep("all", np.ones(len(ids), bool)); rep("model>=0.4", A["oi"] >= 0.4)
for h in sorted(set(H)): rep(f"H={h}", H == h)
p = f"{ROOT}/results/inc_simple.json"; O = json.load(open(p)) if os.path.exists(p) else {}; O[NAME] = dict(summary=SUM, per_sys=R, fold_seed=0); json.dump(O, open(p, "w"))
