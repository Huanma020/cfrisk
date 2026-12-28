"""A89 step D: TwinPrior on the image population (48 systems; same learner, inputs and clipping as scripts/sys_eval.py with the
A80 choice). For each version of the same systems -- `feat` (DINOv2-S features, CWM predictor), `phys` (simulator coordinates
through the readout, CWM predictor), `physd` (as phys, target = readout of the twin frame, so readout noise cancels), `state` (the state world model of scripts/sys_ab.py on the same episodes and queries) --
 (1) leave-series-out inside the 48 systems: every value of behaviour, H, disturbance, and five task folds;
 (2) transfer: prior fitted on the 240 state systems of stage 1 (no image system seen), applied to all 48.
State R2 per target system pooled over the four families: model prediction (0,1), residual reuse (1,1), prior, best constants
per (system, family). usage: CTX=1 CTXSEL=nn_logged_med,nn_logged_q90 CLIP=1 python scripts/sysimg_eval.py -> results/sysimg_eval.jsonl"""
import json, os, sys
import numpy as np
assert os.environ.get("CTX") == "1" and os.environ.get("CLIP") == "1" and os.environ.get("CTXSEL") == "nn_logged_med,nn_logged_q90"
here = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(here); src = open(os.path.join(here, "sys_eval.py")).read(); src = src[:src.index("def r2s(")]; S = "/var/tmp/cfrisk/sysimg"
def pop(base, sysfile, ab):
    s = src.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(base)).replace('"data/systems_stage1.json"', repr(sysfile)).replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab); assert s != src
    ns = {"__file__": os.path.join(here, "sys_eval.py")}; exec(s, ns)
    for v in ns["ALL"].values():      # an ensemble spread of exactly 0 (three seeds agree after the readout) gives log 0: floor at -30
        for d in v: d["X"] = np.nan_to_num(np.asarray(d["X"], dtype=np.float32), neginf=-30.0, posinf=30.0)
    return ns
def score(d, M):
    be = np.clip(M[1].predict(d["X"]), 0, 1.5); al = np.clip(M[0].predict(d["X"]), 0, 1.5); sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
    A = np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); th = np.linalg.solve(A + 1e-12 * np.eye(2), [d["rt"].sum(), d["ct"].sum()])
    return dict(sst=float(d["tt"].sum()), model=sse(0, 1), reuse=sse(1, 1), prior=sse(al, be), best=sse(*th), a_star=float(th[0]), b_star=float(th[1]), a_prior=float(np.average(al, weights=d["rr"])), b_prior=float(np.average(be, weights=d["cc"])))
def summ(R):   # R: {system: [per-family score]}
    r2 = {k: np.array([1 - sum(f[k] for f in v) / sum(f["sst"] for f in v) for v in R.values()]) for k in ("model", "reuse", "prior", "best")}
    o = {f"med_{k}": float(np.median(v)) for k, v in r2.items()}; o.update(n=len(R), prior_gt_reuse=int((r2["prior"] > r2["reuse"]).sum()), prior_gt_model=int((r2["prior"] > r2["model"]).sum()), gap_closed=float(np.median((r2["prior"] - r2["reuse"]) / np.maximum(r2["best"] - r2["reuse"], 1e-9))))
    for f_, fam in enumerate(("support", "local", "uniform", "flip")): o[fam] = {k: float(np.median([v[f_][k] for v in R.values()])) for k in ("a_star", "b_star", "a_prior", "b_prior")} | {"reuse": float(np.median([1 - v[f_]["reuse"] / v[f_]["sst"] for v in R.values()])), "prior": float(np.median([1 - v[f_]["prior"] / v[f_]["sst"] for v in R.values()])), "model": float(np.median([1 - v[f_]["model"] / v[f_]["sst"] for v in R.values()]))}
    return o
src_pop = pop(os.path.expanduser("~/cfrisk_data/sys1"), "data/systems_stage1.json", "ab"); M0 = src_pop["fit"](src_pop["ids"], "ab"); out = dict(exp="sysimg_eval", versions={})
for ver, base, ab in (("feat", S, "ab_feat"), ("phys", S, "ab_phys"), ("physd", S, "ab_physd"), ("state", S + "/state", "ab")):
    if not os.path.isdir(f"{base}/{ab}"): continue
    P = pop(base, "data/systems_img.json", ab); ids, SP, ALL = P["ids"], P["SP"], P["ALL"]; res = {"transfer_from_state_population": summ({i: [score(d, M0) for d in ALL[i]] for i in ids})}; per = {}
    tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); splits = [(ax, v) for ax in ("behaviour", "H", "disturbance") for v in sorted({SP[i][ax] for i in ids}, key=str)] + [("taskfold", k) for k in range(5)]
    for ax, v in splits:
        tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; M = P["fit"]([i for i in ids if i not in tgt], "ab"); R = {i: [score(d, M) for d in ALL[i]] for i in tgt}; res[f"{ax}={v}"] = summ(R)
        if ax == "taskfold": per.update(R)
    res["taskfolds_all"] = summ(per); out["versions"][ver] = dict(n_sys=len(ids), res=res)
    for k, q in res.items(): print(f"{ver:5s} {k:32s} n={q['n']:2d} | median R2 model {q['med_model']:.3f} reuse {q['med_reuse']:.3f} prior {q['med_prior']:.3f} best {q['med_best']:.3f} | prior>reuse {q['prior_gt_reuse']}/{q['n']} | uniform a* {q['uniform']['a_star']:.2f} b* {q['uniform']['b_star']:.2f}", flush=True)
open(os.path.join(ROOT, "results/sysimg_eval.jsonl"), "a").write(json.dumps(out) + "\n")
