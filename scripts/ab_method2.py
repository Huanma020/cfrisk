"""Stage 0c: coordinate-token alpha-beta transport with predictive variance.
Rows = (query, active coordinate). Per-token alpha_j(x), beta_j(x) (boosted trees, alternating weighted least squares)
and residual variance v_j(x) (trees on log squared residual, calibrated by a global factor on the sources).
Gain = c(y_obs) - E_eps c(mu + alpha r + beta c + sqrt(v) eps), K samples: removes the Jensen bias of plugging a shrunk mean
into a nonlinear cost. Features (units of the training-increment std, no batch scale): token: log|c_j|, log|r_j|,
log ens_j(c), log ens_j(a), sign(r_j c_j); query: the eight features of ab_method.py. Dimension-agnostic.
Settings and splits as in ab_method.py. Variants reported: ab (mean only, plug-in), abv (with sampling)."""
import json, os, sys, glob
import numpy as np, xgboost as xgb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AB = "/var/tmp/cfrisk/ab"; FAMS = ["support", "local", "uniform", "flip"]; rng = np.random.default_rng(0)
fam_of = lambda T: "mw" if T.startswith("mw_") else ("rm" if T in ("can", "lift", "square", "tool_hang") else "ms"); NSUB = int(os.environ.get("NSUB", 1500)); K = 16; EPS = 1e-6
P = dict(n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0)
def tok(z, f, idx=None):
    m = z["active"]; D = int(m.sum()); sl = slice(None) if idx is None else idx
    r = z["r"][sl][:, m].astype(np.float64); c = z[f"c_{f}"][sl][:, m].astype(np.float64); t = z[f"t_{f}"][sl][:, m].astype(np.float64); ec = z[f"ens_{f}"][sl][:, m].astype(np.float64); ea = z["ens_a"][sl][:, m].astype(np.float64)
    nr = np.linalg.norm(r, axis=1) / np.sqrt(D) + 1e-9; nc = np.linalg.norm(c, axis=1) / np.sqrt(D) + 1e-9; nec = np.linalg.norm(ec, axis=1) / np.sqrt(D) + 1e-9; nea = np.linalg.norm(ea, axis=1) / np.sqrt(D) + 1e-9
    q = np.stack([np.log(nc), np.log(nr), np.log(nec), np.log(nea), np.log(nec / nc), np.log(nr / nc), (r * c).sum(1) / (nr * nc * D), z[f"adist_{f}"][sl] / np.sqrt(z["n_act"])], 1)
    L = lambda u: np.log(np.abs(u) + EPS)
    X = np.concatenate([np.stack([L(c), L(r), L(ec), L(ea), np.sign(r * c), L(c) - np.log(nc)[:, None], L(r) - np.log(nr)[:, None]], 2), np.repeat(q[:, None, :], D, 1)], 2).reshape(-1, 15).astype(np.float32)
    return X, r.reshape(-1), c.reshape(-1), t.reshape(-1), D
files = sorted(glob.glob(f"{AB}/*.npz")); Z = {}
for p in files:
    z = dict(np.load(p)); T, s = os.path.basename(p)[:-4].rsplit("_s", 1); z["n_act"] = 16 if T.startswith("mw_") else 28; Z[(T, int(s))] = z
tasks = sorted({k[0] for k in Z}); is_src = lambda k: k[0].startswith("mw_") or k[1] < 5; is_tgt = lambda k: k[0].startswith("mw_") or k[1] >= 5
def fit(keys):
    Xs, R, C, Tt, W = [], [], [], [], []
    for k in keys:
        z = Z[k]
        for f in FAMS:
            idx = np.sort(rng.choice(len(z["r"]), min(NSUB, len(z["r"])), replace=False)); X, r, c, t, D = tok(z, f, idx)
            if len(t) > 12000: j = rng.choice(len(t), 12000, replace=False); X, r, c, t = X[j], r[j], c[j], t[j]
            Xs.append(X); R.append(r); C.append(c); Tt.append(t); W.append(np.full(len(t), 1.0 / (np.mean(t * t) + 1e-9)))
    X = np.concatenate(Xs); r = np.concatenate(R); c = np.concatenate(C); t = np.concatenate(Tt); w = np.concatenate(W); al = np.zeros(len(t)); be = np.ones(len(t))
    for it in range(2):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((t - al * r) / np.where(np.abs(c) < 1e-9, 1e-9, c), -4, 4), sample_weight=w * c * c + 1e-12); be = mb.predict(X)
        ma = xgb.XGBRegressor(**P).fit(X, np.clip((t - be * c) / np.where(np.abs(r) < 1e-9, 1e-9, r), -4, 4), sample_weight=w * r * r + 1e-12); al = ma.predict(X)
    e2 = (t - al * r - be * c) ** 2; mv = xgb.XGBRegressor(**P).fit(X, np.log(e2 + EPS ** 2)); cal = float(np.sum(w * e2) / np.sum(w * np.exp(mv.predict(X))))
    return ma, mb, mv, cal
def evalk(k, M):
    ma, mb, mv, cal = M; z = Z[k]; m = z["active"]; out = {}; idx = np.sort(rng.choice(len(z["r"]), min(4000, len(z["r"])), replace=False)); eps = np.random.default_rng(1).standard_normal((K, len(idx), int(m.sum())))
    cost = lambda s: np.linalg.norm((s - z["goal"][idx]) / z["sdo"], axis=-1); cy = cost(z["y"][idx])
    for f in FAMS:
        X, r, c, t, D = tok(z, f, idx); al = ma.predict(X); be = mb.predict(X); v = cal * np.exp(mv.predict(X)); sh = (len(idx), D); pred = (al * r + be * c).reshape(sh); tt = t.reshape(sh); rr_, cc_ = r.reshape(sh), c.reshape(sh)
        sst = (tt ** 2).sum(); R2 = lambda p: float(1 - ((tt - p) ** 2).sum() / sst); g = cy - cost(z[f"ycf_{f}"][idx])
        def gain(p, sd=None):
            full = np.repeat(z["base"][idx][None], 1 if sd is None else K, 0).copy(); add = p[None] if sd is None else p[None] + sd[None] * eps
            full[:, :, m] += add * z["sd_d"][m]; return cy - cost(full).mean(0)
        G = dict(rr=gain(rr_ + cc_), oi=gain(cc_), ab=gain(pred), abv=gain(pred, np.sqrt(v).reshape(sh))); sc = G["rr"].std() + 1e-9
        o = dict(r2_rr=R2(rr_ + cc_), r2_oi=R2(cc_), r2_ab=R2(pred), nll_cal=float(np.mean((tt - pred) ** 2 / v.reshape(sh))))
        for kk, e in G.items(): o["ope_" + kk] = float(abs(e.mean() - g.mean())); o["rm_" + kk] = float(np.sqrt(np.mean((e - g) ** 2)) / sc)
        out[f] = o
    return out
res_all = {}
for setting in sys.argv[1:] or ["within", "xfam"]:
    res = {}
    for T in tasks:
        first = [t for t in tasks if fam_of(t) == fam_of(T)][0]
        if not (setting == "xfam" and T != first):
            M = fit([k for k in Z if is_src(k) and k[0] != T and ((fam_of(k[0]) == fam_of(T)) if setting == "within" else (fam_of(k[0]) != fam_of(T)) if setting == "xfam" else True)])
        E = [evalk(k, M) for k in Z if is_tgt(k) and k[0] == T]; res[T] = {f: {kk: float(np.mean([e[f][kk] for e in E])) for kk in E[0][f]} for f in FAMS}
        res[T]["all"] = {kk: float(np.mean([res[T][f][kk] for f in FAMS])) for kk in res[T]["support"]}
    res_all[setting] = res
    for grp in ["rm", "ms", "mw"]:
        x = [res[T] for T in res if fam_of(T) == grp]; mean = lambda k, f="all": np.mean([q[f][k] for q in x]); n = lambda a, b: sum(q["all"][a] < q["all"][b] for q in x)
        print(f"[{setting:6s}] {grp} n={len(x):2d} | R2 rr {mean('r2_rr'):.3f} oi {mean('r2_oi'):.3f} ab {mean('r2_ab'):.3f} | OPE rr {mean('ope_rr'):.4f} oi {mean('ope_oi'):.4f} ab {mean('ope_ab'):.4f} abv {mean('ope_abv'):.4f} (abv<rr {n('ope_abv','ope_rr')}/{len(x)}) | RMSE/s rr {mean('rm_rr'):.3f} ab {mean('rm_ab'):.3f} abv {mean('rm_abv'):.3f} (abv<rr {n('rm_abv','rm_rr')}/{len(x)}) | e2/v {mean('nll_cal'):.2f}", flush=True)
        for f in FAMS: print(f"          {f:8s} R2 rr {mean('r2_rr', f):.3f} ab {mean('r2_ab', f):.3f} | OPE rr {mean('ope_rr', f):.4f} oi {mean('ope_oi', f):.4f} ab {mean('ope_ab', f):.4f} abv {mean('ope_abv', f):.4f} | RMSE/s rr {mean('rm_rr', f):.3f} abv {mean('rm_abv', f):.3f}")
open(os.path.join(ROOT, "results/ab_method2.jsonl"), "a").write(json.dumps(dict(exp="ab_method2", nsub=NSUB, out=res_all)) + "\n")
