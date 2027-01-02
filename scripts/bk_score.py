"""Scoring script of PROTOCOL_BK.md: leave one simulator out among the four published simulators, physical increments.
Systems of the published kind: the 14 published datasets (HandReach 7, FetchReach 2, Ball-in-Cup 2, BlueROV 3) and the 32 variants
of data/systems_bk.json (dumps of scripts/cwm_ab_inc.py; each dataset one system, its uniform alternatives fill the four families).
For a held-out simulator S the sources are all datasets of the other three simulators; the targets are the variants of S.
PRIMARY rule: the system-level map (eight inputs) trained on these sources only. Also scored: model prediction, residual reuse,
two constants fitted on the sources (each source system weighted equally, as in fit_all), the full prior on the sources, the
system-level map trained on development systems + sources and on development systems only, a ridge map and a one-input linear
map of each source system's best constants, best constants on the target's twins (cross-fitted over two halves of the parents).
Runs ONCE: refuses if results/bk_score.jsonl exists or without CFRISK_BK_SEALED=1.  REHEARSE=1: published datasets only, as
sources and as targets (all of them scored before; writes results/bk_rehearse.jsonl).
usage: DEV=/var/tmp/cfrisk/devinc CFRISK_BK_SEALED=1 python scripts/bk_score.py"""
import json, os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
REH = os.environ.get("REHEARSE") == "1"; OUT = f"{ROOT}/results/" + ("bk_rehearse.jsonl" if REH else "bk_score.jsonl")
assert REH or (os.environ.get("CFRISK_BK_SEALED") == "1" and not os.path.exists(OUT)), "already scored or CFRISK_BK_SEALED not set"
if REH and os.path.exists(OUT): os.remove(OUT)
import sysimg_main as sm
from sklearn.linear_model import Ridge
DUMPS = os.environ.get("BK_DUMPS", "/var/tmp/cfrisk/cwm/outputs/ab_inc"); DEV = os.environ["DEV"]; nd = sm.pop(DEV, "data/systems_img.json", "ab_inc"); ids = sorted(nd["ALL"]); S8 = slice(10, 18); SIMS = ("hand", "fetch", "cup", "bluerov")
def load(p):
    z = dict(np.load(p)); sp = "inc"; N, E, K1 = z[f"{sp}_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1)
    g = {k: z[f"{sp}_{k}"].reshape(-1) for k in ("rr", "cc", "rc", "rt", "ct", "tt")}; D = float(z[f"{sp}_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z[f"{sp}_ea"][:, None, None]) + 1e-9, bc(z[f"{sp}_ec"][:, None]) + 1e-9
    X = np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc), g["rc"] / (nr * nc * D), bc(z["adist"][:, None]), bc(z["nn_q"][:, None]), bc(z["nn_logged"][:, None, None]), np.full(len(nr), z["nn_ctx"][0]), np.full(len(nr), z["nn_ctx"][1])], 1).astype(np.float32)
    return dict(X=np.concatenate([X, np.tile(np.nanmedian(X[:, :6], 0), (len(X), 1))], 1), g=g, N=N, W=z["W"], D=D)
variants = [o["name"] for o in json.load(open(f"{ROOT}/data/systems_bk.json"))]; B = {}; sim_of = {}
for p in sorted(glob.glob(f"{DUMPS}/*_dinov2s_cls.npz")):
    n = os.path.basename(p).replace("_dinov2s_cls.npz", ""); s = n.split("_")[1] if n.startswith("bk_") else next(x for x in SIMS if n.startswith(x))
    if n.startswith("bk_") and (REH or n not in variants): continue
    B[n] = load(p); sim_of[n] = s; nd["ALL"]["k_" + n] = dict(D=B[n]["D"], fam={f: dict(X=B[n]["X"], **B[n]["g"]) for f in sm.FAMS})
pub = [n for n in B if not n.startswith("bk_")]; assert len(pub) == 14, pub
if not REH: assert all(v in B for v in variants), [v for v in variants if v not in B]
cl = lambda v: np.clip(v, 0, 1.5); Xd, gd = nd["gather"](ids); Md8 = nd["fit_mean"](Xd[:, S8], gd)
def best(b):
    g = b["g"]; A = np.array([[g["rr"].sum(), g["rc"].sum()], [g["rc"].sum(), g["cc"].sum()]]); return np.linalg.solve(A, np.array([g["rt"].sum(), g["ct"].sum()]))
for S in SIMS:
    src = [n for n in B if sim_of[n] != S]; tg = [n for n in B if sim_of[n] == S and (REH or n.startswith("bk_"))]; ks = ["k_" + n for n in src]
    Xs, gs = nd["gather"](ks); M8, M18 = nd["fit_mean"](Xs[:, S8], gs), nd["fit_mean"](Xs, gs); Xw, gw = nd["gather"](ids + ks); Mw8 = nd["fit_mean"](Xw[:, S8], gw)
    w = gs["w"]; A = np.array([[(w * gs["rr"]).sum(), (w * gs["rc"]).sum()], [(w * gs["rc"]).sum(), (w * gs["cc"]).sum()]]); thc = np.linalg.solve(A, np.array([(w * gs["rt"]).sum(), (w * gs["ct"]).sum()]))
    F = np.stack([B[n]["X"][0, S8] for n in src]); Y = np.stack([best(B[n]) for n in src]); mu, sd = F.mean(0), F.std(0) + 1e-9; rid = Ridge(alpha=1.0).fit((F - mu) / sd, Y); one = np.polyfit(F[:, 7], Y[:, 0], 1), np.polyfit(F[:, 7], Y[:, 1], 1)   # F[:, 7] = median log(n_r / n_c)
    for n in tg:
        b = B[n]; g = b["g"]; N = b["N"]; s_ = lambda a, c: (g["tt"] - 2 * a * g["rt"] - 2 * c * g["ct"] + a * a * g["rr"] + c * c * g["cc"] + 2 * a * c * g["rc"]).reshape(N, -1).sum(1); T = g["tt"].reshape(N, -1).sum(1); x8 = b["X"][:, S8]
        r_ = cl(rid.predict((x8[:1] - mu) / sd)[0]); o_ = cl(np.array([np.polyval(one[0], x8[0, 7]), np.polyval(one[1], x8[0, 7])]))
        P = dict(map8=(cl(M8[0].predict(x8)), cl(M8[1].predict(x8))), prior=(cl(M18[0].predict(b["X"])), cl(M18[1].predict(b["X"]))), map8_mixed=(cl(Mw8[0].predict(x8)), cl(Mw8[1].predict(x8))), map8_dev=(cl(Md8[0].predict(x8)), cl(Md8[1].predict(x8))),
                 const=(thc[0], thc[1]), ridge=(r_[0], r_[1]), onefeat=(o_[0], o_[1]))
        e = dict(model=s_(0, 1), reuse=s_(1, 1), **{k: s_(*v) for k, v in P.items()}); G = {k: v.reshape(N, -1).sum(1) for k, v in g.items()}; half = np.random.default_rng(0).permutation(N) % 2; ec_ = np.empty(N)
        for h in (0, 1):
            m = half != h; th = np.linalg.solve(np.array([[G["rr"][m].sum(), G["rc"][m].sum()], [G["rc"][m].sum(), G["cc"][m].sum()]]), np.array([G["rt"][m].sum(), G["ct"][m].sum()])); ec_[half == h] = s_(th[0], th[1])[half == h]
        e["best_const_cv"] = ec_; R2 = {k: float(1 - v.sum() / T.sum()) for k, v in e.items()}; ci = lambda k: np.quantile([(wb @ (e["reuse"] - e[k])) / (wb @ T) for wb in b["W"]], [.025, .975]).tolist()
        out = dict(exp="bk_rehearse" if REH else "bk_score", dataset=n, simulator=S, n_src=len(src), R2=R2, ci_minus_reuse={k: ci(k) for k in P}, coef={k: [float(np.mean(v[0])), float(np.mean(v[1]))] for k, v in P.items()}, best=best(b).tolist())
        open(OUT, "a").write(json.dumps(out) + "\n"); print(n, " ".join(f"{k} {v:.3f}" for k, v in R2.items()))
R = [json.loads(l) for l in open(OUT)]; d = lambda a, c: np.array([r["R2"][a] - r["R2"][c] for r in R]); m = d("map8", "reuse"); k = d("map8", "const"); strong = np.array([r["R2"]["model"] >= 0.4 for r in R])
persim = {S: float(np.median([r["R2"]["map8"] - r["R2"]["reuse"] for r in R if r["simulator"] == S])) for S in SIMS}
crit = dict(K1=dict(above_reuse=int((m > 0).sum()), n=len(R), median=float(np.median(m)), ok=bool((m > 0).sum() >= 0.75 * len(R) and np.median(m) > 0)),
            K2=dict(above_const=int((k > 0).sum()), median=float(np.median(k)), ok=bool((k > 0).sum() > 0.5 * len(R) and np.median(k) > 0)),
            K3=dict(median_by_simulator=persim, ok=bool(sum(v > 0 for v in persim.values()) >= 3)),
            K4=dict(n_strong=int(strong.sum()), above_reuse=int((m[strong] > 0).sum()), ok=bool(strong.sum() > 0 and (m[strong] > 0).sum() >= 0.75 * strong.sum())))
open(OUT, "a").write(json.dumps(dict(exp="criteria", **crit)) + "\n")
print("medians:", {a: round(float(np.median([r["R2"][a] for r in R])), 3) for a in R[0]["R2"]})
for q, c in crit.items(): print(q, "PASS" if c["ok"] else "FAIL", c)
