"""Transfer of the TwinPrior trained on the Meta-World image population (340 systems, DINOv2-S, system-level medians) to
another set of image systems, applied unchanged.  A target whose task is one of the 50 development tasks is scored with the
models of the four development task folds that do not contain it (the folds of scripts/sysimg_main.py); other targets with
the models of all 340 systems.  Readout coordinates and feature space.  Development results (nothing sealed).
env SYSIMG (development dumps), TGT (target base), TGTFILE (target specifications), NAME.  -> results/pop_transfer.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); DEV = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); TGT = os.environ["TGT"]; TF = os.environ["TGTFILE"]; os.environ["SYSIMG"] = DEV; os.environ["SYSCTX"] = "1"
import sysimg_main as sm
K = ("oi", "rr", "a1_blearn", "alearn_b1", "gconst", "full", "oracle")
def tci(v, tasks, nb=2000):
    tk = sorted(set(tasks)); ix = {t: [j for j, x in enumerate(tasks) if x == t] for t in tk}; rs = np.random.default_rng(0); b = [np.median(v[np.concatenate([ix[tk[k]] for k in rs.choice(len(tk), len(tk))])]) for _ in range(nb)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for ver, ab in (("physd", "ab_physd"), ("feat", "ab_feat")):
    nd = sm.pop(DEV, "data/systems_img.json", ab); nt = sm.pop(TGT, TF, ab); dev = list(nd["ids"]); SPd = nd["SP"]; T = sorted(nt["ids"]); SP = nt["SP"]; tasks = [SP[i]["task"] for i in T]
    tk = sorted({SPd[i]["task"] for i in dev}); perm = np.random.default_rng(5).permutation(len(tk)); FOLD = {tk[perm[k]]: k % 5 for k in range(len(tk))}; P = {}
    for v in sorted({FOLD.get(t, -1) for t in tasks}):
        F = sm.fit_all(nd, [i for i in dev if FOLD[SPd[i]["task"]] != v]); P.update({i: nt["one"](i, F[:5]) for i in T if FOLD.get(SP[i]["task"], -1) == v})
    M = {k: np.array([P[i][k] for i in T]) for k in K}; d = M["full"] - M["rr"]; dc = M["full"] - M["gconst"]; den = M["oracle"] - M["rr"]; g = den > 0.01
    out = dict(exp="pop_transfer", name=os.environ.get("NAME", ""), target=TGT, version=ver, n=len(T), median={k: float(np.median(M[k])) for k in K}, above={k: int((M["full"] > M[k]).sum()) for k in K if k != "full"}, const_above_rr=int((M["gconst"] > M["rr"]).sum()),
               prior_minus_rr=[float(np.median(d))] + tci(d, tasks), prior_minus_const=[float(np.median(dc))] + tci(dc, tasks), gap_closed=float(np.median(d[g] / den[g])),
               by_H={str(h): dict(n=int(sum(SP[i]["H"] == h for i in T)), **{k: float(np.median([P[i][k] for i in T if SP[i]["H"] == h])) for k in ("oi", "rr", "gconst", "full", "oracle")}) for h in sorted({SP[i]["H"] for i in T})}, per_sys=P)
    open(os.path.join(ROOT, "results/pop_transfer.jsonl"), "a").write(json.dumps(out) + "\n"); m = out["median"]
    print(f"{out['name']} {ver:5s} n={len(T)} model {m['oi']:.3f} reuse {m['rr']:.3f} const {m['gconst']:.3f} b-only {m['a1_blearn']:.3f} a-only {m['alearn_b1']:.3f} prior {m['full']:.3f} best {m['oracle']:.3f} | above reuse {out['above']['rr']} const {out['above']['gconst']} a-only {out['above']['alearn_b1']} | prior-reuse {out['prior_minus_rr'][0]:+.3f} [{out['prior_minus_rr'][1]:+.3f},{out['prior_minus_rr'][2]:+.3f}] prior-const {out['prior_minus_const'][0]:+.3f} [{out['prior_minus_const'][1]:+.3f},{out['prior_minus_const'][2]:+.3f}] gap {out['gap_closed']:.2f}", flush=True)
