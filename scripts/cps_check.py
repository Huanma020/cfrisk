"""Counterfactual prediction sets: the keep/drop check of PROTOCOL_CPS.md (development systems, readout coordinates, no
world-model training). usage: SYSIMG=/var/tmp/cfrisk/sysimg340 python scripts/cps_check.py  -> results/cps_check.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); ns = sm.pop(S, "data/systems_img.json", "ab_physd"); ALL, SP, FAMS, xgb, P, pab = ns["ALL"], ns["SP"], sm.FAMS, ns["xgb"], ns["P"], ns["pab"]; ids = sorted(ALL); NSUB = 600
tasks = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}; fold = {i: FOLD[SP[i]["task"]] for i in ids}; print(len(ids), "systems", flush=True)
def rows(sid, M, sub):
    """per query-alternative rows of one system under coefficient models M: inputs, state score, reuse score, model score, gains"""
    Sx = ALL[sid]; m, D = Sx["m"], Sx["D"]; n = len(Sx["r"]); cost = lambda s: np.linalg.norm((s - Sx["goal"]) / Sx["sdo"], axis=-1); cy = cost(Sx["y"]); r = Sx["r"]; out = []
    def gain(p): full = Sx["base"].copy(); full[:, m] += p * Sx["sd_d"][m]; return cy - cost(full)
    sg = float(np.std(np.concatenate([gain(r + Sx["fam"][f]["c"]) for f in FAMS]))) + 1e-9
    for f in FAMS:
        d = Sx["fam"][f]; al, be = pab(M, d["X"]); pred = al[:, None] * r + be[:, None] * d["c"]; q = lambda a, b: np.sqrt(np.maximum(d["tt"] - 2 * a * d["rt"] - 2 * b * d["ct"] + a ** 2 * d["rr"] + b ** 2 * d["cc"] + 2 * a * b * d["rc"], 0) / D)
        full = Sx["base"].copy(); full[:, m] += pred * Sx["sd_d"][m]; ec = np.linalg.norm((d["ycf"] - full) / Sx["sdo"], axis=-1) / sg; g = (cy - cost(d["ycf"])) / sg; gh = gain(pred) / sg
        i = np.random.default_rng(abs(hash((sid, f))) % 2 ** 31 if False else int(SP[sid]["seed"]) * 4 + FAMS.index(f)).choice(n, min(NSUB, n), replace=False) if sub else np.arange(n)
        out.append(dict(X=d["X"][i], e=q(al, be)[i], err=q(1.0, 1.0)[i], eoi=q(0.0, 1.0)[i], ec=ec[i], g=g[i], gh=gh[i], rn=np.sqrt(d["rr"] / D)))
    o = {k: np.concatenate([x[k] for x in out]) for k in out[0] if k != "rn"}; o["rn"] = out[0]["rn"]; return o
def fitm(src): return ns["fit_mean"](*ns["gather"](src))
def wq(v, w, a): o = np.argsort(v); c = np.cumsum(w[o]) / w.sum(); return float(v[o][min(np.searchsorted(c, a), len(v) - 1)])
LOG = lambda x: np.log(np.abs(x) + 1e-6); RES = {}; LV = (0.9, 0.8)
for k in range(5):
    tgt = [i for i in ids if fold[i] == k]; sf = [j for j in range(5) if j != k]; src = [i for i in ids if fold[i] != k]; Mk = fitm(src); R = {}
    for j in sf: Mj = fitm([i for i in src if fold[i] != j]); R.update({i: rows(i, Mj, True) for i in src if fold[i] == j}); print("fold", k, "cross-fit", j, flush=True)
    KEYS = dict(e="e", ec="ec", gd=None); H = {kk: [] for kk in KEYS}; NSC = {kk: [] for kk in KEYS}; W = []; ERR = []
    for j in sf:
        tr = [i for i in src if fold[i] != j]; va = [i for i in src if fold[i] == j]; Xt = np.concatenate([R[i]["X"] for i in tr]); Xv = np.concatenate([R[i]["X"] for i in va]); get = lambda I, kk: np.concatenate([(R[i]["gh"] - R[i]["g"]) if kk == "gd" else R[i][kk] for i in I])
        for kk in KEYS: h = xgb.XGBRegressor(**P).fit(Xt, LOG(get(tr, kk))); H[kk].append(h); NSC[kk].append(get(va, kk) / np.exp(h.predict(Xv)))
        nt = {}; [nt.__setitem__(SP[i]["task"], nt.get(SP[i]["task"], 0) + len(R[i]["e"])) for i in va]; W.append(np.concatenate([np.full(len(R[i]["e"]), 1.0 / nt[SP[i]["task"]]) for i in va])); ERR.append(get(va, "err"))
    W = np.concatenate(W); Q = {(kk, a): wq(np.concatenate(NSC[kk]), W, a) for kk in KEYS for a in LV}; QC = {a: wq(np.concatenate(ERR), W, a) for a in LV}; print("fold", k, "quantiles", {f"{a}{b}": round(v, 3) for (a, b), v in Q.items()}, "const", QC, flush=True)
    for i in tgt:
        T = rows(i, Mk, False); rad = {kk: np.exp(np.mean([h.predict(T["X"]) for h in H[kk]], 0)) for kk in KEYS}; o = dict(task=SP[i]["task"], beh=SP[i]["behaviour"], H=SP[i]["H"], dist=SP[i]["disturbance"], fold=k)
        for a in LV:
            Rs = Q[("e", a)] * rad["e"]; rl = float(np.quantile(T["rn"], a)); L = T["gh"] - Q[("gd", a)] * rad["gd"]; Lt = T["gh"] - Q[("ec", a)] * rad["ec"]; pt = T["gh"] > 0
            o[f"L{int(a * 100)}"] = dict(cov=float((T["e"] <= Rs).mean()), rad=float(np.median(Rs)), cov_log=float((T["eoi"] <= rl).mean()), cov_log_prior=float((T["e"] <= rl).mean()), rad_log=rl, cov_const=float((T["err"] <= QC[a]).mean()), rad_const=QC[a], cov_gain=float((T["g"] >= L).mean()), cov_tri=float((T["ec"] <= Q[("ec", a)] * rad["ec"]).mean()),
                dec={nm: dict(n=int(ad.sum()), harm=int((ad & (T["g"] < 0)).sum()), real=float((T["g"] * ad).mean())) for nm, ad in (("point", pt), ("set", L > 0), ("tri", Lt > 0))}, n=len(pt), oracle=float(np.maximum(T["g"], 0).mean()))
        RES[i] = o
    json.dump(RES, open(f"{ROOT}/results/cps_check.json", "w"))
v = lambda f, a="L90": np.array([f(RES[i][a]) for i in ids]); out = {}
for a in ("L90", "L80"):
    cov = v(lambda o: o["cov"], a); dec = {nm: dict(n=int(v(lambda o: o["dec"][nm]["n"], a).sum()), harm=int(v(lambda o: o["dec"][nm]["harm"], a).sum()), real=float(v(lambda o: o["dec"][nm]["real"], a).mean())) for nm in ("point", "set", "tri")}
    for nm in dec: dec[nm]["harm_share"] = dec[nm]["harm"] / max(dec[nm]["n"], 1)
    out[a] = dict(mean_cov=float(cov.mean()), share_sys_cov80=float((cov >= 0.8).mean()), min_cov=float(cov.min()), cov_log=float(v(lambda o: o["cov_log"], a).mean()), cov_log_prior=float(v(lambda o: o["cov_log_prior"], a).mean()), cov_const=float(v(lambda o: o["cov_const"], a).mean()), share_sys_cov80_const=float((v(lambda o: o["cov_const"], a) >= 0.8).mean()),
        med_rad=float(np.median(v(lambda o: o["rad"], a))), med_rad_const=float(np.median(v(lambda o: o["rad_const"], a))), med_rad_log=float(np.median(v(lambda o: o["rad_log"], a))), cov_gain=float(v(lambda o: o["cov_gain"], a).mean()), cov_tri=float(v(lambda o: o["cov_tri"], a).mean()), dec=dec, oracle=float(v(lambda o: o["oracle"], a).mean()))
    print(a, json.dumps(out[a], indent=0)[:1500])
o = out["L90"]; d = o["dec"]; C = dict(a=bool(o["mean_cov"] >= 0.88 and o["share_sys_cov80"] >= 0.85), b=bool(o["cov_log"] < 0.80), c=bool(o["med_rad"] <= 0.85 * o["med_rad_const"]), d=bool(d["set"]["harm_share"] <= d["point"]["harm_share"] * 2 / 3 and d["point"]["real"] > 0 and d["set"]["real"] >= 0.5 * d["point"]["real"]))
print("criteria", C, "ALL PASS" if all(C.values()) else "NOT ALL"); by = {}
for ax in ("beh", "H", "dist"):
    for val in sorted({RES[i][ax] for i in ids}, key=str): I = [i for i in ids if RES[i][ax] == val]; by[f"{ax}={val}"] = dict(n=len(I), cov=float(np.mean([RES[i]["L90"]["cov"] for i in I])), cov_const=float(np.mean([RES[i]["L90"]["cov_const"] for i in I])), rad=float(np.median([RES[i]["L90"]["rad"] for i in I])))
print(json.dumps(by)); json.dump(dict(summary=out, criteria=C, by=by, per_sys=RES), open(f"{ROOT}/results/cps_check.json", "w"))
