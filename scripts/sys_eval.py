"""A77: leave-series-out evaluation of alpha-beta transport on the stage-1 system population.
Query-level model (per-query alpha(x), beta(x); alternating weighted least squares with boosted trees), features:
eight dimensionless query features + action coverage (nn distance) [+ nine system-context features with CTX=1].
Variants: ab (full), b0 (alpha fixed to 0: ignores the surprise; trained the same way), shuf (trained with r permuted
across queries within each source file: the pairing control, evaluated with true r).
Splits: axis=value left out (sources: all systems with another value), for every value of behaviour, disturbance, H, wm,
obs_noise; plus 5 task folds. Metric: state R2 per target system (pooled over the four families unless FAM given)."""
import json, os, sys, glob
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = os.path.expanduser("~/cfrisk_data/sys1"); FAMS = ["support", "local", "uniform", "flip"]; rng = np.random.default_rng(0)
SP = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/systems_stage1.json")))}; CTX = os.environ.get("CTX", "0") == "1"; CLIP = os.environ.get("CLIP", "0") == "1"; CTXSEL = [x for x in os.environ.get("CTXSEL", "").split(",") if x]; NSUB = int(os.environ.get("NSUB", 600))
P = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
def load(p):
    z = dict(np.load(p)); sid = os.path.basename(p)[:-4]; m = z["active"]; D = int(m.sum()); out = []; r = z["r"][:, m].astype(np.float64); nr = np.linalg.norm(r, axis=1) / np.sqrt(D) + 1e-9; ea = np.linalg.norm(z["ens_a"][:, m], axis=1) / np.sqrt(D) + 1e-9
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); nc = np.linalg.norm(c, axis=1) / np.sqrt(D) + 1e-9; ec = np.linalg.norm(z[f"ens_{f}"][:, m], axis=1) / np.sqrt(D) + 1e-9
        X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), (r * c).sum(1) / (nr * nc * D), z[f"adist_{f}"] / np.sqrt(float(z["n_act"])), z[f"nn_{f}"], z["nn_logged"]], 1)
        if CTX: cv = z["ctx"] if not CTXSEL else z["ctx"][[list(z["ctx_names"]).index(n_) for n_ in CTXSEL]]; X = np.concatenate([X, np.tile(cv, (len(X), 1))], 1)
        out.append(dict(sid=sid, fam=f, X=X.astype(np.float32), rr=(r * r).sum(1), cc=(c * c).sum(1), rc=(r * c).sum(1), rt=(r * t).sum(1), ct=(c * t).sum(1), tt=(t * t).sum(1), r=r, c=c, t=t))
    return out
ALL = {}
for p in sorted(glob.glob(f"{B}/ab/*.npz")):
    try: ALL[os.path.basename(p)[:-4]] = load(p)
    except Exception as e: print("skip", p, repr(e)[:80])
ids = sorted(ALL); print(len(ids), "systems", flush=True)
def fit(src, mode):
    Xs, G = [], {k: [] for k in ["rr", "cc", "rc", "rt", "ct", "w"]}
    for sid in src:
        for d in ALL[sid]:
            i = rng.choice(len(d["rr"]), min(NSUB, len(d["rr"])), replace=False); Xs.append(d["X"][i]); w = 1.0 / (d["tt"].mean() + 1e-9)
            if mode == "shuf":
                j = rng.permutation(i); rs = d["r"][j]; G["rr"].append((rs * rs).sum(1)); G["rc"].append((rs * d["c"][i]).sum(1)); G["rt"].append((rs * d["t"][i]).sum(1))
            else:
                for k in ["rr", "rc", "rt"]: G[k].append(d[k][i])
            for k in ["cc", "ct"]: G[k].append(d[k][i])
            G["w"].append(np.full(len(i), w))
    X = np.concatenate(Xs); g = {k: np.concatenate(v) for k, v in G.items()}; al = np.zeros(len(X)); ma = None
    for it in range(1 if mode == "b0" else 3):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - al * g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=g["w"] * g["cc"] + 1e-12); be = mb.predict(X)
        if mode != "b0": ma = xgb.XGBRegressor(**P).fit(X, np.clip((g["rt"] - be * g["rc"]) / (g["rr"] + 1e-12), -5, 5), sample_weight=g["w"] * g["rr"] + 1e-12); al = ma.predict(X)
    return ma, mb
def r2s(sid, M):
    o = {}
    for d in ALL[sid]:
        be = M[1].predict(d["X"]); al = M[0].predict(d["X"]) if M[0] is not None else 0 * be
        if CLIP: be = np.clip(be, 0, 1.5); al = np.clip(al, 0, 1.5)
        sse = lambda a_, b_: (d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum(); sst = d["tt"].sum()
        o[d["fam"]] = dict(m=1 - sse(al, be) / sst, rr=1 - sse(1, 1) / sst, oi=1 - sse(0, 1) / sst, alpha=float(np.mean(al)), beta=float(np.mean(be)))
    return o
splits = [(ax, v) for ax in ["behaviour", "disturbance", "H", "wm", "obs_noise"] for v in sorted({SP[i][ax] for i in ids}, key=str)]
tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk)); splits += [("taskfold", k) for k in range(5)]
want = sys.argv[1:]; res = {}
for ax, v in splits:
    if want and ax not in want: continue
    tgt = [i for i in ids if (SP[i][ax] == v if ax != "taskfold" else tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v))]; src = [i for i in ids if i not in tgt]
    if ax != "taskfold": src = [i for i in src]   # other values of the axis only (tasks may overlap)
    M = {mode: fit(src, mode) for mode in ["ab", "b0", "shuf"]}; R = {i: {mode: r2s(i, M[mode]) for mode in M} for i in tgt}
    mean = lambda mode, key, fams=FAMS: float(np.mean([np.mean([R[i][mode][f][key] for f in fams]) for i in tgt])); win = lambda a_, b_: sum(np.mean([R[i][a_[0]][f][a_[1]] for f in FAMS]) > np.mean([R[i][b_[0]][f][b_[1]] for f in FAMS]) for i in tgt)
    res[f"{ax}={v}"] = dict(n=len(tgt), ab=mean("ab", "m"), b0=mean("b0", "m"), shuf=mean("shuf", "m"), rr=mean("ab", "rr"), oi=mean("ab", "oi"), ab_gt_rr=int(win(("ab", "m"), ("ab", "rr"))), ab_gt_b0=int(win(("ab", "m"), ("b0", "m"))),
                            fam={f: dict(ab=mean("ab", "m", [f]), b0=mean("b0", "m", [f]), rr=mean("ab", "rr", [f]), oi=mean("ab", "oi", [f]), alpha=mean("ab", "alpha", [f]), beta=mean("ab", "beta", [f])) for f in FAMS}, per_sys={i: {m_: float(np.mean([R[i][m_][f]["m"] for f in FAMS])) for m_ in M} | {"rr": float(np.mean([R[i]["ab"][f]["rr"] for f in FAMS]))} for i in tgt})
    q = res[f"{ax}={v}"]; q['med_ab'] = float(np.median([x_['ab'] for x_ in q['per_sys'].values()])); q['med_rr'] = float(np.median([x_['rr'] for x_ in q['per_sys'].values()])); print(f'med rr {q["med_rr"]:.3f} ab {q["med_ab"]:.3f} | ', end=''); print(f"{ax+'='+str(v):22s} n={q['n']:3d} | R2 rr {q['rr']:.3f} oi {q['oi']:.3f} | b0 {q['b0']:.3f} shuf {q['shuf']:.3f} ab {q['ab']:.3f} | ab>rr {q['ab_gt_rr']}/{q['n']} ab>b0 {q['ab_gt_b0']}/{q['n']} | " + " ".join(f"{f[:3]} {q['fam'][f]['rr']:.2f}>{q['fam'][f]['ab']:.2f}(a{q['fam'][f]['alpha']:.2f},b{q['fam'][f]['beta']:.2f})" for f in FAMS), flush=True)
open(os.path.join(ROOT, "results/sys_eval.jsonl"), "a").write(json.dumps(dict(exp="sys_eval", ctx=CTX, clip=CLIP, ctxsel=CTXSEL, nsub=NSUB, n_sys=len(ids), res=res)) + "\n")
