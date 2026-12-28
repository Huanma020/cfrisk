"""A81: gain level and decisions on the stage-1 population, leave-series-out.
Mean model as sys_eval.py (coverage-only context, alpha/beta clipped to [0,1.5]). Predictive distribution: cross-fitted
(two halves of the source systems) residuals u = t - alpha r - beta c give (i) a tree model of log(|u|^2/D) and (ii) a pool of
normalised radii rho = |u|/sqrt(D v). Estimated gain = c(y_obs) - mean_k c(base + (alpha r + beta c + e_k) sd_d), with
  ab  : e = 0 (plug-in)            abg : e = sqrt(v) xi, xi Gaussian
  abr : e = sqrt(v) rho_k u_k, u_k uniform direction (heavy-tailed radius resampled from source systems)
  abp : as abr, per-dimension scale from the target's own factual surprise profile (mean r_d^2, normalised)
Baselines: rr (alpha=beta=1), oi (alpha=0,beta=1), avg of the two gains. Metrics per target system: OPE error
|mean est - mean g| averaged over the four families; RMSE / std(g); action selection among the four alternatives
(realised gain of the argmax; 'stay' variant keeps the logged action when the best estimate is <= 0)."""
import json, os, sys, glob
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = os.path.expanduser("~/cfrisk_data/sys1"); FAMS = ["support", "local", "uniform", "flip"]; rng = np.random.default_rng(0)
SP = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/systems_stage1.json")))}; NSUB = int(os.environ.get("NSUB", 600)); K = 32; NQ = int(os.environ.get("NQ", 2000)); CS = ["nn_logged_med", "nn_logged_q90"]
P = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
def load(p):
    z = dict(np.load(p)); m = z["active"]; D = int(m.sum()); r = z["r"][:, m].astype(np.float64); nr = np.linalg.norm(r, axis=1) / np.sqrt(D) + 1e-9; ea = np.linalg.norm(z["ens_a"][:, m], axis=1) / np.sqrt(D) + 1e-9
    cv = z["ctx"][[list(z["ctx_names"]).index(n_) for n_ in CS]]; S = dict(m=m, D=D, r=r, base=z["base"], y=z["y"], goal=z["goal"], sdo=z["sdo"], sd_d=z["sd_d"], prof=(r ** 2).mean(0) / ((r ** 2).mean() + 1e-12), fam={})
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); nc = np.linalg.norm(c, axis=1) / np.sqrt(D) + 1e-9; ec = np.linalg.norm(z[f"ens_{f}"][:, m], axis=1) / np.sqrt(D) + 1e-9
        X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), (r * c).sum(1) / (nr * nc * D), z[f"adist_{f}"] / np.sqrt(float(z["n_act"])), z[f"nn_{f}"], z["nn_logged"]], 1)
        X = np.concatenate([X, np.tile(cv, (len(X), 1))], 1)
        S["fam"][f] = dict(X=X.astype(np.float32), rr=(r * r).sum(1), cc=(c * c).sum(1), rc=(r * c).sum(1), rt=(r * t).sum(1), ct=(c * t).sum(1), tt=(t * t).sum(1), c=c, ycf=z[f"ycf_{f}"])
    return S
ALL = {}
for p in sorted(glob.glob(f"{B}/ab/*.npz")):
    try: ALL[os.path.basename(p)[:-4]] = load(p)
    except Exception as e: print("skip", p, repr(e)[:80])
ids = sorted(ALL); print(len(ids), "systems", flush=True)
def gather(src):
    Xs, G = [], {k: [] for k in ["rr", "cc", "rc", "rt", "ct", "tt", "w", "D"]}
    for sid in src:
        for f in FAMS:
            d = ALL[sid]["fam"][f]; i = rng.choice(len(d["rr"]), min(NSUB, len(d["rr"])), replace=False); Xs.append(d["X"][i])
            for k in ["rr", "rc", "rt", "cc", "ct", "tt"]: G[k].append(d[k][i])
            G["w"].append(np.full(len(i), 1.0 / (d["tt"].mean() + 1e-9))); G["D"].append(np.full(len(i), ALL[sid]["D"]))
    return np.concatenate(Xs), {k: np.concatenate(v) for k, v in G.items()}
def fit_mean(X, g):
    al = np.zeros(len(X))
    for it in range(3):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - al * g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=g["w"] * g["cc"] + 1e-12); be = mb.predict(X)
        ma = xgb.XGBRegressor(**P).fit(X, np.clip((g["rt"] - be * g["rc"]) / (g["rr"] + 1e-12), -5, 5), sample_weight=g["w"] * g["rr"] + 1e-12); al = ma.predict(X)
    return ma, mb
pab = lambda M, X: (np.clip(M[0].predict(X), 0, 1.5), np.clip(M[1].predict(X), 0, 1.5))
def fit(src):
    src = list(src); pr = np.random.default_rng(3).permutation(len(src)); H = [[src[i] for i in pr[::2]], [src[i] for i in pr[1::2]]]; dat = [gather(h) for h in H]; Ms = [fit_mean(*d) for d in dat]; Xv, lv = [], []
    for h in (0, 1):
        X, g = dat[h]; al, be = pab(Ms[1 - h], X); u2 = np.maximum(g["tt"] - 2 * al * g["rt"] - 2 * be * g["ct"] + al ** 2 * g["rr"] + be ** 2 * g["cc"] + 2 * al * be * g["rc"], 0) / g["D"]; Xv.append(X); lv.append(u2)
    Xv = np.concatenate(Xv); u2 = np.concatenate(lv); mv = xgb.XGBRegressor(**P).fit(Xv, np.log(u2 + 1e-8)); v0 = np.exp(mv.predict(Xv)); cal = float(np.mean(u2 / v0))   # sd^2 = cal v0 has E[u2/sd^2] = 1 on cross-fitted residuals
    rho = np.sqrt(u2 / (cal * v0)); rho = rho[np.random.default_rng(4).choice(len(rho), 20000, replace=False)]
    return Ms, mv, cal, rho
def evals(sid, M):
    Ms, mv, cal, rho = M; S = ALL[sid]; m = S["m"]; D = S["D"]; n = len(S["r"]); idx = np.sort(np.random.default_rng(1).choice(n, min(NQ, n), replace=False)); g_ = np.random.default_rng(2)
    xi = g_.standard_normal((K, len(idx), D)); ud = xi / np.linalg.norm(xi, axis=-1, keepdims=True) * np.sqrt(D); rk = g_.choice(rho, (K, len(idx), 1)); cost = lambda s: np.linalg.norm((s - S["goal"][idx]) / S["sdo"], axis=-1); cy = cost(S["y"][idx]); r = S["r"][idx]; out = {}; E = {}
    def gain(p, e=None):
        full = np.repeat(S["base"][idx][None], 1 if e is None else K, 0).copy(); full[:, :, m] += (p[None] if e is None else p[None] + e) * S["sd_d"][m]; return cy - cost(full).mean(0)
    for f in FAMS:
        d = S["fam"][f]; X = d["X"][idx]; c = d["c"][idx]; ab = [pab(Mi, X) for Mi in Ms]; al = (ab[0][0] + ab[1][0]) / 2; be = (ab[0][1] + ab[1][1]) / 2; sd = np.sqrt(cal * np.exp(mv.predict(X)))[None, :, None]; pred = al[:, None] * r + be[:, None] * c
        g = cy - cost(d["ycf"][idx]); G = dict(rr=gain(r + c), oi=gain(c), ab=gain(pred), abg=gain(pred, sd * xi), abr=gain(pred, sd * rk * ud), abp=gain(pred, sd * rk * ud * np.sqrt(S["prof"])[None, None])); G["avg"] = (G["rr"] + G["oi"]) / 2; E[f] = (g, G)
        u2 = ((d["tt"][idx] - 2 * al * d["rt"][idx] - 2 * be * d["ct"][idx] + al ** 2 * d["rr"][idx] + be ** 2 * d["cc"][idx] + 2 * al * be * d["rc"][idx]) / D); o = dict(calib=float(np.mean(u2) / np.mean(sd ** 2)), gbar=float(g.mean()), gstd=float(g.std()))
        for k, e in G.items(): o["ope_" + k] = float(abs(e.mean() - g.mean())); o["rm_" + k] = float(np.sqrt(np.mean((e - g) ** 2)) / (g.std() + 1e-9))
        out[f] = o
    gt = np.stack([E[f][0] for f in FAMS], 1); sel = dict(oracle=float(gt.max(1).mean()), rand=float(gt.mean()), oracle_stay=float(np.maximum(gt.max(1), 0).mean()))
    for k in E[FAMS[0]][1]:
        est = np.stack([E[f][1][k] for f in FAMS], 1); j = est.argmax(1); real = gt[np.arange(len(j)), j]; sel[k] = float(real.mean()); sel[k + "_stay"] = float(np.where(est.max(1) > 0, real, 0).mean())
    out["sel"] = sel; return out
splits = [(ax, v) for ax in ["behaviour", "disturbance", "H", "wm", "obs_noise"] for v in sorted({SP[i][ax] for i in ids}, key=str)]
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); splits += [("taskfold", k) for k in range(5)]
want = sys.argv[1:]; MET = ["rr", "oi", "avg", "ab", "abg", "abr", "abp"]
for ax, v in splits:
    if want and ax not in want: continue
    tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; src = [i for i in ids if i not in tgt]; M = fit(src); R = {i: evals(i, M) for i in tgt}
    ope = {k: np.array([np.mean([R[i][f]["ope_" + k] for f in FAMS]) for i in tgt]) for k in MET}; rm = {k: np.array([np.mean([R[i][f]["rm_" + k] for f in FAMS]) for i in tgt]) for k in MET}
    cap = {k: np.array([R[i]["sel"][k] / (R[i]["sel"]["oracle"] + 1e-12) for i in tgt]) for k in MET}; caps = {k: np.array([R[i]["sel"][k + "_stay"] / (R[i]["sel"]["oracle_stay"] + 1e-12) for i in tgt]) for k in MET}
    q = dict(n=len(tgt), ope_mean={k: float(ope[k].mean()) for k in MET}, ope_medratio={k: float(np.median(ope[k] / (ope["rr"] + 1e-12))) for k in MET}, ope_win={k: int((ope[k] < ope["rr"]).sum()) for k in MET}, rm_med={k: float(np.median(rm[k])) for k in MET}, rm_win={k: int((rm[k] < rm["rr"]).sum()) for k in MET},
             cap_med={k: float(np.median(cap[k])) for k in MET}, cap_win={k: int((cap[k] > cap["rr"]).sum()) for k in MET}, caps_med={k: float(np.median(caps[k])) for k in MET}, caps_win={k: int((caps[k] > caps["rr"]).sum()) for k in MET}, calib_med=float(np.median([np.mean([R[i][f]["calib"] for f in FAMS]) for i in tgt])), per_sys=R)
    print(f"{ax+'='+str(v):20s} n={q['n']:3d} calib {q['calib_med']:.2f}\n   OPE medratio " + " ".join(f"{k} {q['ope_medratio'][k]:.2f}({q['ope_win'][k]})" for k in MET) + "\n   RMSE/s med   " + " ".join(f"{k} {q['rm_med'][k]:.3f}({q['rm_win'][k]})" for k in MET) + "\n   select cap   " + " ".join(f"{k} {q['cap_med'][k]:.3f}({q['cap_win'][k]})" for k in MET) + "\n   select+stay  " + " ".join(f"{k} {q['caps_med'][k]:.3f}({q['caps_win'][k]})" for k in MET), flush=True)
    open(os.path.join(ROOT, "results/sys_gain.jsonl"), "a").write(json.dumps(dict(exp="sys_gain", split=f"{ax}={v}", nsub=NSUB, nq=NQ, K=K, res=q)) + "\n")
