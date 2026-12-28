"""A82: value of a few target twins on top of the cross-system prior (stage-1 population, leave-series-out).
k twin queries of the target system (each with the four alternative actions and exact outcomes) are revealed.
  prior      : alpha0(x), beta0(x) from the other series (k ignored)
  prior+k    : per family, alpha = (1+da) alpha0(x), beta = (1+db) beta0(x); (da, db) by ridge least squares on the k twins,
               ridge = K0 pseudo-queries (K0 = 30, fixed in advance), i.e. shrunk towards the prior
  rr+k       : the same two-parameter fit around alpha = beta = 1 (shrunk towards residual reuse, same K0)
  target-k   : per family, unregularised least-squares constants (alpha, beta) from the k twins only
Metric: state R2 on 2,000 other queries of the target, pooled over the four families; median over target systems."""
import json, os, sys
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def fit(src):")])
KS = [10, 30, 100, 300, 1000]; K0 = 30.0
def solve(A, b, lam): return np.linalg.solve(A + lam, b)
def evals(sid, M):
    S = ALL[sid]; n = len(S["r"]); pr = np.random.default_rng(int(sid[3:]) + 7).permutation(n); te = pr[:2000]; pool = pr[2000:]; res = {}; sse = {}; sst = 0.0
    def add(key, f, a_, b_):
        d = S["fam"][f]; sse[key] = sse.get(key, 0.0) + float((d["tt"][te] - 2 * a_ * d["rt"][te] - 2 * b_ * d["ct"][te] + a_ ** 2 * d["rr"][te] + b_ ** 2 * d["cc"][te] + 2 * a_ * b_ * d["rc"][te]).sum())
    for f in FAMS:
        d = S["fam"][f]; al0, be0 = pab(M, d["X"]); sst += float(d["tt"][te].sum()); add("rr", f, 1.0, 1.0); add("prior", f, al0[te], be0[te]); pq = pool[:2000]
        th0 = np.array([(al0[pq] * d["rr"][pq]).sum() / d["rr"][pq].sum(), (be0[pq] * d["cc"][pq]).sum() / d["cc"][pq].sum()]); add("priorconst", f, th0[0], th0[1])   # prior summarised as two constants (no twins used)
        At = np.array([[d["rr"][te].sum(), d["rc"][te].sum()], [d["rc"][te].sum(), d["cc"][te].sum()]]); o_ = solve(At, np.array([d["rt"][te].sum(), d["ct"][te].sum()]), 1e-12 * np.eye(2)); add("oracleconst", f, o_[0], o_[1])
        for k in KS:
            i = pool[:k]
            for name, a0, b0 in (("prior+", al0, be0), ("rr+", np.ones(n), np.ones(n))):
                A = np.array([[(a0[i] ** 2 * d["rr"][i]).sum(), (a0[i] * b0[i] * d["rc"][i]).sum()], [(a0[i] * b0[i] * d["rc"][i]).sum(), (b0[i] ** 2 * d["cc"][i]).sum()]])
                b = np.array([(a0[i] * (d["rt"][i] - a0[i] * d["rr"][i] - b0[i] * d["rc"][i])).sum(), (b0[i] * (d["ct"][i] - a0[i] * d["rc"][i] - b0[i] * d["cc"][i])).sum()])
                dl = solve(A, b, np.diag(np.diag(A)) * K0 / k + 1e-12 * np.eye(2)); add(f"{name}{k}", f, (1 + dl[0]) * a0[te], (1 + dl[1]) * b0[te])
            A = np.array([[d["rr"][i].sum(), d["rc"][i].sum()], [d["rc"][i].sum(), d["cc"][i].sum()]]); bb = np.array([d["rt"][i].sum(), d["ct"][i].sum()]); ab_ = solve(A, bb, 1e-12 * np.eye(2)); add(f"target{k}", f, ab_[0], ab_[1])
            for K1 in (3.0, 10.0, 30.0):   # empirical-Bayes constants: least squares shrunk towards the prior's system-level constants th0
                L = np.diag(np.diag(A)) * K1 / k; e_ = solve(A, bb + L @ th0, L + 1e-12 * np.eye(2)); add(f"eb{int(K1)}_{k}", f, e_[0], e_[1])
    return {k_: 1 - v / sst for k_, v in sse.items()}
splits = [(ax, v) for ax in ["behaviour", "disturbance", "H", "wm", "obs_noise"] for v in sorted({SP[i][ax] for i in ids}, key=str)]; want = sys.argv[1:]
for ax, v in splits:
    if want and ax not in want: continue
    tgt = [i for i in ids if SP[i][ax] == v]; src = [i for i in ids if i not in tgt]; M = fit_mean(*gather(src)); R = {i: evals(i, M) for i in tgt}; med = lambda k_: float(np.median([R[i][k_] for i in tgt])); win = lambda a_, b_: int(sum(R[i][a_] > R[i][b_] for i in tgt))
    q = dict(n=len(tgt), med={k_: med(k_) for k_ in R[tgt[0]]}, prior_gt_target={k: win("prior", f"target{k}") for k in KS}, priork_gt_target={k: win(f"prior+{k}", f"target{k}") for k in KS}, priork_gt_rrk={k: win(f"prior+{k}", f"rr+{k}") for k in KS}, priork_gt_prior={k: win(f"prior+{k}", "prior") for k in KS}, per_sys=R)
    q["eb_gt_target"] = {K1: {k: win(f"eb{K1}_{k}", f"target{k}") for k in KS} for K1 in (3, 10, 30)}
    print(f"{ax+'='+str(v):20s} n={q['n']:3d} rr {q['med']['rr']:.3f} prior {q['med']['prior']:.3f} priorconst {q['med']['priorconst']:.3f} oracleconst {q['med']['oracleconst']:.3f}\n" + "\n".join(f"   k={k:4d} target {q['med'][f'target{k}']:.3f} rr+k {q['med'][f'rr+{k}']:.3f} prior+k {q['med'][f'prior+{k}']:.3f} eb3/10/30 " + "/".join(f"{q['med'][f'eb{K1}_{k}']:.3f}({q['eb_gt_target'][K1][k]})" for K1 in (3, 10, 30)) + f" | prior>target {q['prior_gt_target'][k]} prior+k>target {q['priork_gt_target'][k]} prior+k>rr+k {q['priork_gt_rrk'][k]} prior+k>prior {q['priork_gt_prior'][k]}" for k in KS), flush=True)
    open(os.path.join(ROOT, "results/sys_fewshot.jsonl"), "a").write(json.dumps(dict(exp="sys_fewshot2", split=f"{ax}={v}", K0=K0, res=q)) + "\n")
