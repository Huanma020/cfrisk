"""A89 step D, simple baseline for TwinPrior on the image population: constants (alpha, beta) fitted on the SAME training systems
as the prior (weights as in sys_eval.fit: 1 / mean tt per system and family), one pair for all families (`const`) or one pair
per query family (`const_fam`), compared with the prior on the same target systems. Splits: transfer from the 240 state systems;
five task folds inside the image population. usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 python scripts/sysimg_const.py
-> results/sysimg_const.jsonl"""
import json, os, sys
import numpy as np
assert os.environ.get("CTX") == "1" and os.environ.get("CLIP") == "1" and os.environ.get("CTXSEL") == "nn_logged_med,nn_logged_q90"
here = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(here); src = open(os.path.join(here, "sys_eval.py")).read(); src = src[:src.index("def r2s(")]; S = "/var/tmp/cfrisk/sysimg"
def pop(base, sysfile, ab):
    s = src.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(base)).replace('"data/systems_stage1.json"', repr(sysfile)).replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab); assert s != src
    ns = {"__file__": os.path.join(here, "sys_eval.py")}; exec(s, ns)
    for v in ns["ALL"].values():
        for d in v: d["X"] = np.nan_to_num(np.asarray(d["X"], dtype=np.float32), neginf=-30.0, posinf=30.0)
    return ns
def consts(ALL, ids):
    A = np.zeros((4, 2, 2)); b = np.zeros((4, 2))
    for i in ids:
        for f, d in enumerate(ALL[i]):
            w = 1.0 / (d["tt"].mean() + 1e-9); A[f] += w * np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); b[f] += w * np.array([d["rt"].sum(), d["ct"].sum()])
    return np.linalg.solve(A.sum(0), b.sum(0)), [np.linalg.solve(A[f] + 1e-12 * np.eye(2), b[f]) for f in range(4)]
def sse(d, a_, b_): return float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
def score(ALL, tgt, M, C):
    g, fam = C; R = {}
    for i in tgt:
        v = dict(sst=0, model=0, reuse=0, prior=0, const=0, const_fam=0)
        for f, d in enumerate(ALL[i]):
            al = np.clip(M[0].predict(d["X"]), 0, 1.5); be = np.clip(M[1].predict(d["X"]), 0, 1.5)
            for k, (a_, b_) in dict(model=(0, 1), reuse=(1, 1), prior=(al, be), const=np.clip(g, 0, 1.5), const_fam=np.clip(fam[f], 0, 1.5)).items(): v[k] += sse(d, a_, b_)
            v["sst"] += float(d["tt"].sum())
        R[i] = {k: 1 - v[k] / v["sst"] for k in v if k != "sst"}
    return R
def summ(R):
    r = {k: np.array([v[k] for v in R.values()]) for k in ("model", "reuse", "prior", "const", "const_fam")}; rng = np.random.default_rng(0); n = len(R)
    o = {f"med_{k}": float(np.median(v)) for k, v in r.items()}; o.update({f"mean_{k}": float(v.mean()) for k, v in r.items()}); o["n"] = n
    for k in ("reuse", "const", "const_fam", "model"):
        dlt = r["prior"] - r[k]; bs = [np.median(dlt[rng.integers(0, n, n)]) for _ in range(2000)]
        o[f"prior_minus_{k}"] = dict(median=float(np.median(dlt)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], wins=int((dlt > 0).sum()))
    return o
src_pop = pop(os.path.expanduser("~/cfrisk_data/sys1"), "data/systems_stage1.json", "ab"); M0 = src_pop["fit"](src_pop["ids"], "ab"); C0 = consts(src_pop["ALL"], src_pop["ids"]); out = dict(exp="sysimg_const", versions={})
out["state_population_consts"] = dict(all=[float(x) for x in C0[0]], fam=[[float(x) for x in c] for c in C0[1]])
for ver, base, ab in (("feat", S, "ab_feat"), ("physd", S, "ab_physd"), ("phys", S, "ab_phys"), ("state", S + "/state", "ab")):
    if not os.path.isdir(f"{base}/{ab}"): continue
    P = pop(base, "data/systems_img.json", ab); ids, SP, ALL = P["ids"], P["SP"], P["ALL"]; res = {"transfer": summ(score(ALL, ids, M0, C0))}; per = {}
    tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk))
    for v in range(5):
        tgt = [i for i in ids if tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v)]; tr = [i for i in ids if i not in tgt]; per.update(score(ALL, tgt, P["fit"](tr, "ab"), consts(ALL, tr)))
    res["taskfolds"] = summ(per); out["versions"][ver] = dict(n_sys=len(ids), res=res)
    for k, q in res.items(): print(f"{ver:5s} {k:9s} n={q['n']:2d} | median R2 model {q['med_model']:.3f} reuse {q['med_reuse']:.3f} const {q['med_const']:.3f} const/family {q['med_const_fam']:.3f} prior {q['med_prior']:.3f} | prior - const/family {q['prior_minus_const_fam']['median']:+.3f} [{q['prior_minus_const_fam']['ci'][0]:+.3f},{q['prior_minus_const_fam']['ci'][1]:+.3f}] wins {q['prior_minus_const_fam']['wins']}/{q['n']} | prior - reuse {q['prior_minus_reuse']['median']:+.3f} wins {q['prior_minus_reuse']['wins']}/{q['n']}", flush=True)
open(os.path.join(ROOT, "results/sysimg_const.jsonl"), "a").write(json.dumps(out) + "\n")
