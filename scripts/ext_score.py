"""Scoring script of PROTOCOL_EXT.md: the external simulator BlueROV of the published benchmark, physical increments.
Sources: the development image systems in physical increments (DEV, ab_inc) plus the eleven benchmark datasets of HandReach,
FetchReach and Ball-in-Cup (dumps of scripts/cwm_ab_inc.py; each dataset one system, its uniform alternatives fill the four
families), exactly as scripts/cwm_prior_inc_loso.py with nothing held out.  Target: the dump(s) given as arguments.
Rules scored: model prediction, residual reuse, the system-level map (eight inputs; PRIMARY), the full prior, the same two trained
on the development systems only, best constants on the target's twins (cross-fitted over two halves of the parents).
Runs ONCE: refuses if results/ext_score.jsonl exists or without CFRISK_EXT_SEALED=1.
usage: DEV=/var/tmp/cfrisk/devinc CFRISK_EXT_SEALED=1 python scripts/ext_score.py DUMP.npz [DUMP.npz ...]"""
import json, os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
OUT = f"{ROOT}/results/ext_score.jsonl"; assert os.environ.get("CFRISK_EXT_SEALED") == "1" and not os.path.exists(OUT), "already scored or CFRISK_EXT_SEALED not set"
import sysimg_main as sm
DEV = os.environ["DEV"]; nd = sm.pop(DEV, "data/systems_img.json", "ab_inc"); ids = sorted(nd["ALL"]); S8 = slice(10, 18)
def load(p):
    z = dict(np.load(p)); sp = "inc"; N, E, K1 = z[f"{sp}_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1)
    g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    return dict(X=np.concatenate([X, np.tile(np.nanmedian(X[:, :6], 0), (len(X), 1))], 1), g=g, N=N, W=z["W"], D=D)
add = []
for p in sorted(glob.glob("/var/tmp/cfrisk/cwm/outputs/ab_inc/*.npz")):
    n = os.path.basename(p).replace("_dinov2s_cls.npz", "")
    if n.split("_")[0] in ("hand", "fetch", "cup"): b = load(p); nd["ALL"]["cwm_" + n] = dict(D=b["D"], fam={f: dict(X=b["X"], **b["g"]) for f in sm.FAMS}); add.append("cwm_" + n)
assert len(add) == 11, add
Xw, gw = nd["gather"](ids + add); Mw, Mw8 = nd["fit_mean"](Xw, gw), nd["fit_mean"](Xw[:, S8], gw); Xd, gd = nd["gather"](ids); Md, Md8 = nd["fit_mean"](Xd, gd), nd["fit_mean"](Xd[:, S8], gd); cl = lambda v: np.clip(v, 0, 1.5)
for p in sys.argv[1:]:
    b = load(p); g = b["g"]; N = b["N"]; s_ = lambda a, c: (g["tt"] - 2 * a * g["rt"] - 2 * c * g["ct"] + a * a * g["rr"] + c * c * g["cc"] + 2 * a * c * g["rc"]).reshape(N, -1).sum(1); T = g["tt"].reshape(N, -1).sum(1)
    P = dict(map8=(cl(Mw8[0].predict(b["X"][:, S8])), cl(Mw8[1].predict(b["X"][:, S8]))), prior=(cl(Mw[0].predict(b["X"])), cl(Mw[1].predict(b["X"]))), map8_dev=(cl(Md8[0].predict(b["X"][:, S8])), cl(Md8[1].predict(b["X"][:, S8]))), prior_dev=(cl(Md[0].predict(b["X"])), cl(Md[1].predict(b["X"]))))
    e = dict(model=s_(0, 1), reuse=s_(1, 1), **{k: s_(*v) for k, v in P.items()}); G = {k: v.reshape(N, -1).sum(1) for k, v in g.items()}; half = np.random.default_rng(0).permutation(N) % 2; ec_ = np.empty(N)
    for h in (0, 1):
        m = half != h; th = np.linalg.solve(np.array([[G["rr"][m].sum(), G["rc"][m].sum()], [G["rc"][m].sum(), G["cc"][m].sum()]]), np.array([G["rt"][m].sum(), G["ct"][m].sum()])); ec_[half == h] = s_(th[0], th[1])[half == h]
    e["best_const_cv"] = ec_; ci = lambda k: np.quantile([(w @ (e["reuse"] - e[k])) / (w @ T) for w in b["W"]], [.025, .975]).tolist(); R2 = {k: float(1 - v.sum() / T.sum()) for k, v in e.items()}
    th = np.linalg.solve(np.array([[G["rr"].sum(), G["rc"].sum()], [G["rc"].sum(), G["cc"].sum()]]), np.array([G["rt"].sum(), G["ct"].sum()]))
    crit = dict(E1=dict(map8_minus_reuse=R2["map8"] - R2["reuse"], ok=bool(R2["map8"] - R2["reuse"] >= -0.01)), E2=dict(map8_minus_model=R2["map8"] - R2["model"], ok=bool(R2["map8"] > R2["model"])), E3=dict(map8_minus_map8_dev=R2["map8"] - R2["map8_dev"], ok=bool(R2["map8"] >= R2["map8_dev"])))
    out = dict(exp="ext_score", dump=os.path.basename(p), n_dev=len(ids), added=add, R2=R2, ci_minus_reuse={k: ci(k) for k in P}, coef={k: [float(v[0].mean()), float(v[1].mean())] for k, v in P.items()}, best=[float(th[0]), float(th[1])], criteria=crit)
    open(OUT, "a").write(json.dumps(out) + "\n"); print(out["dump"], " ".join(f"{k} {v:.3f}" for k, v in R2.items())); print("  best constants", np.round(th, 3), "| coefficients", {k: np.round(v, 2).tolist() for k, v in out["coef"].items()}); print("  map8 - reuse CI", np.round(out["ci_minus_reuse"]["map8"], 3))
    for q, c in crit.items(): print("  ", q, "PASS" if c["ok"] else "FAIL", c)
