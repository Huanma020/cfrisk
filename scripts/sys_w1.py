"""A90 (review W1): is learning alpha necessary? Five task folds over the 240 systems; pooled state R2 per target system for
fixed and partly learned coefficients: (1,0) copy the factual outcome, (1,0.25), (1,0.5), (1,b_src) with one global beta fitted
on the sources, (1,beta(x)) learned beta only, (alpha(x),1) learned alpha only, (alpha(x),beta(x)) full, (a_src,b_src) two
global constants, oracle constants per family. -> results/sys_w1.jsonl (one line per system)."""
import json, os, sys
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def fit(src):")])
cl = lambda v: np.clip(v, 0, 1.5)
def fit_all(src):
    X, g = gather(src); M = fit_mean(X, g)
    mb1 = xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=g["w"] * g["cc"] + 1e-12)
    ma1 = xgb.XGBRegressor(**P).fit(X, np.clip((g["rt"] - g["rc"]) / (g["rr"] + 1e-12), -5, 5), sample_weight=g["w"] * g["rr"] + 1e-12)
    w = g["w"]; b1 = float((w * (g["ct"] - g["rc"])).sum() / (w * g["cc"]).sum()); A = np.array([[(w * g["rr"]).sum(), (w * g["rc"]).sum()], [(w * g["rc"]).sum(), (w * g["cc"]).sum()]]); th = np.linalg.solve(A, np.array([(w * g["rt"]).sum(), (w * g["ct"]).sum()]))
    return M, mb1, ma1, b1, th
def one(sid, F):
    M, mb1, ma1, b1, th = F; num = {}; sst = 0.0
    for f in FAMS:
        d = ALL[sid]["fam"][f]; al, be = pab(M, d["X"]); sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
        o = np.linalg.solve(np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]) + 1e-12 * np.eye(2), np.array([d["rt"].sum(), d["ct"].sum()])); bo = float((d["ct"] - d["rc"]).sum() / d["cc"].sum())
        for k, v in (("oi", sse(0, 1)), ("rr", sse(1, 1)), ("a1_b0", sse(1, 0)), ("a1_b025", sse(1, 0.25)), ("a1_b05", sse(1, 0.5)), ("a1_bsrc", sse(1, b1)), ("a1_blearn", sse(1, cl(mb1.predict(d["X"])))), ("alearn_b1", sse(cl(ma1.predict(d["X"])), 1)),
                     ("full", sse(al, be)), ("gconst", sse(*th)), ("a1_boracle", sse(1, bo)), ("oracle", sse(*o))): num[k] = num.get(k, 0.0) + v
        sst += float(d["tt"].sum())
    return {k: 1 - v / sst for k, v in num.items()}
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); R = []
for v in range(5):
    tgt = [i for i in ids if tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v)]; src = [i for i in ids if i not in tgt]; F = fit_all(src)
    for i in tgt: r = dict(exp="sys_w1", fold=v, sys=i, task=SP[i]["task"], b_src=F[3], **one(i, F)); R.append(r); open(os.path.join(ROOT, "results/sys_w1.jsonl"), "a").write(json.dumps(r) + "\n")
    print("fold", v, len(tgt), flush=True)
K = ["oi", "rr", "a1_b0", "a1_b025", "a1_b05", "a1_bsrc", "a1_blearn", "alearn_b1", "gconst", "full", "a1_boracle", "oracle"]; T = sorted({r["task"] for r in R}); rs = np.random.default_rng(0)
for k in K:
    v = np.array([r[k] for r in R]); d = np.array([r["full"] - r[k] for r in R]); bt = []
    for _ in range(2000):
        tt = rs.choice(len(T), len(T)); ix = np.concatenate([[j for j, r in enumerate(R) if r["task"] == T[t]] for t in tt]); bt.append(np.median(d[ix]))
    print(f"{k:11s} median R2 {np.median(v):.3f}  full better on {int((d > 0).sum())}/{len(R)}  median(full - this) {np.median(d):+.3f}  95% CI by task bootstrap [{np.percentile(bt, 2.5):+.3f}, {np.percentile(bt, 97.5):+.3f}]", flush=True)
