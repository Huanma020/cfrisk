"""A88: gain head on top of the transport prior (stage-1 population, leave-series-out).
Stage 1 as scripts/sys_gain.py (cross-fitted alpha/beta + predictive spread). Stage 2: boosted trees (pseudo-Huber) map
[rr/s, oi/s, plug-in/s, sampled/s, (sampled-rr)/s, 12 dimensionless query features] to g/s, where s is the standard deviation
of the residual-reuse gain over the system's queries (factual). Source rows use stage-1 models fitted on the other half of
the source systems. Metrics per target system: OPE error, RMSE/std(g), Spearman, harm AUROC, action selection."""
import json, os, sys
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def evals(sid, M):")])
P2 = dict(P); P2.update(objective="reg:pseudohubererror", n_estimators=400)
def est(sid, Ml, mv, cal, rho, nq, seed):
    S = ALL[sid]; m = S["m"]; D = S["D"]; n = len(S["r"]); idx = np.sort(np.random.default_rng(seed).choice(n, min(nq, n), replace=False)); g_ = np.random.default_rng(seed + 1)
    xi = g_.standard_normal((K, len(idx), D)); ud = xi / np.linalg.norm(xi, axis=-1, keepdims=True) * np.sqrt(D); rk = g_.choice(rho, (K, len(idx), 1)); cost = lambda s: np.linalg.norm((s - S["goal"][idx]) / S["sdo"], axis=-1); cy = cost(S["y"][idx]); r = S["r"][idx]; E = {}
    def gain(p, e=None):
        full = np.repeat(S["base"][idx][None], 1 if e is None else K, 0).copy(); full[:, :, m] += (p[None] if e is None else p[None] + e) * S["sd_d"][m]; return cy - cost(full).mean(0)
    for f in FAMS:
        d = S["fam"][f]; X = d["X"][idx]; c = d["c"][idx]; ab = [pab(Mi, X) for Mi in Ml]; al = np.mean([a_[0] for a_ in ab], 0); be = np.mean([a_[1] for a_ in ab], 0); sd = np.sqrt(cal * np.exp(mv.predict(X)))[None, :, None]; pred = al[:, None] * r + be[:, None] * c
        E[f] = dict(g=cy - cost(d["ycf"][idx]), rr=gain(r + c), oi=gain(c), ab=gain(pred), abr=gain(pred, sd * rk * ud), X=X, cy=cy)
    s = float(np.concatenate([E[f]["rr"] for f in FAMS]).std() + 1e-9)
    for f in FAMS: e = E[f]; e["F"] = np.concatenate([np.stack([e["rr"] / s, e["oi"] / s, e["ab"] / s, e["abr"] / s, (e["abr"] - e["rr"]) / s, e["cy"] / s], 1), e["X"]], 1).astype(np.float32); e["s"] = s
    return E
def fit2(src):
    src = list(src); Ms, mv, cal, rho = fit(src); pr = np.random.default_rng(3).permutation(len(src)); H = [[src[i] for i in pr[::2]], [src[i] for i in pr[1::2]]]; Fs, ys = [], []
    for h in (0, 1):
        for sid in H[h]:
            E = est(sid, [Ms[1 - h]], mv, cal, rho, 300, 11)
            for f in FAMS: Fs.append(E[f]["F"]); ys.append(E[f]["g"] / E[f]["s"])
    mg = xgb.XGBRegressor(**P2).fit(np.concatenate(Fs), np.clip(np.concatenate(ys), -20, 20)); return Ms, mv, cal, rho, mg
rnk = lambda x: np.argsort(np.argsort(x)).astype(np.float64); MET = ["rr", "oi", "avg", "abr", "gh"]
def evals(sid, M):
    Ms, mv, cal, rho, mg = M; E = est(sid, Ms, mv, cal, rho, NQ, 1); out = {}
    for f in FAMS:
        e = E[f]; e["avg"] = (e["rr"] + e["oi"]) / 2; e["gh"] = mg.predict(e["F"]) * e["s"]; g = e["g"]; harm = g < -0.5 * g.std(); o = {}
        for k in MET: x = e[k]; o["ope_" + k] = float(abs(x.mean() - g.mean())); o["rm_" + k] = float(np.sqrt(np.mean((x - g) ** 2)) / (g.std() + 1e-9)); o["sp_" + k] = float(np.corrcoef(rnk(x), rnk(g))[0, 1]); o["au_" + k] = float((rnk(-x)[harm].mean() - (harm.sum() - 1) / 2) / max((~harm).sum(), 1)) if 0 < harm.sum() < len(g) else float("nan")
        out[f] = o
    gt = np.stack([E[f]["g"] for f in FAMS], 1); sel = dict(oracle=float(gt.max(1).mean()), oracle_stay=float(np.maximum(gt.max(1), 0).mean()))
    for k in MET: x = np.stack([E[f][k] for f in FAMS], 1); j = x.argmax(1); real = gt[np.arange(len(j)), j]; sel[k] = float(real.mean()); sel[k + "_stay"] = float(np.where(x.max(1) > 0, real, 0).mean())
    out["sel"] = sel; return out
splits = [(ax, v) for ax in ["behaviour", "disturbance", "H", "wm", "obs_noise"] for v in sorted({SP[i][ax] for i in ids}, key=str)]
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); splits += [("taskfold", k) for k in range(5)]; want = sys.argv[1:]
for ax, v in splits:
    if want and ax not in want: continue
    tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; src = [i for i in ids if i not in tgt]; M = fit2(src); R = {i: evals(i, M) for i in tgt}; q = dict(n=len(tgt)); line = f"{ax+'='+str(v):20s} n={len(tgt):3d}"
    for key, nm, hi in (("ope_", "OPE ratio", False), ("rm_", "RMSE/s", False), ("sp_", "spearman", True), ("au_", "harm AUROC", True)):
        A = {k: np.array([np.nanmean([R[i][f][key + k] for f in FAMS]) for i in tgt]) for k in MET}; med = {k: float(np.median(A[k] / (A["rr"] + 1e-12))) if key == "ope_" else float(np.nanmedian(A[k])) for k in MET}; win = {k: int(((A[k] > A["rr"]) if hi else (A[k] < A["rr"])).sum()) for k in MET}
        q[key + "med"] = med; q[key + "win"] = win; line += f"\n   {nm:11s} " + " ".join(f"{k} {med[k]:.3f}({win[k]})" for k in MET)
    for key, orc, nm in (("", "oracle", "select"), ("_stay", "oracle_stay", "select+stay")):
        A = {k: np.array([R[i]["sel"][k + key] / (R[i]["sel"][orc] + 1e-12) for i in tgt]) for k in MET}; q["cap" + key + "_med"] = {k: float(np.median(A[k])) for k in MET}; q["cap" + key + "_win"] = {k: int((A[k] > A["rr"]).sum()) for k in MET}; line += f"\n   {nm:11s} " + " ".join(f"{k} {np.median(A[k]):.3f}({int((A[k] > A['rr']).sum())})" for k in MET)
    q["per_sys"] = R; print(line, flush=True); open(os.path.join(ROOT, "results/sys_gain3.jsonl"), "a").write(json.dumps(dict(exp="sys_gain3", split=f"{ax}={v}", res=q)) + "\n")
