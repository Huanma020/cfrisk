"""A93: the main state-level experiments of the paper on the image population with CWM predictors (all systems of
data/systems_img.json that have dumps), same learner, inputs and clipping as the state population (scripts/sys_gain.py,
scripts/sys_w1.py). Versions of the same systems: `physd` (CWM predictor, simulator coordinates through the readout, target =
readout of the twin frame; CWM's reporting space), `feat` (DINOv2-S feature space), `phys` (target = simulator state), `state`
(the MLP ensemble of the main text on the same episodes and queries).
Per version:  (1) five task folds: every row of Table tab:main (fixed and one-coefficient rules, two source constants, full
prior, best constants), the control with alpha = 0, target twins (k = 10, 30, 100; K1 = 3), ART (physd and state only);
(2) leave-one-value-out for behaviour, H, disturbance, strength;  (3) transfer: every model fitted on the 240 state systems
of the main text (MLP world models), applied to the image systems without any image system in training.
usage: VERS="physd feat" python scripts/sysimg_main.py  -> results/sysimg_main.jsonl (one line per version, per-system rows)."""
import json, os, sys, importlib.util, multiprocessing
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg"); FAMS = ["support", "local", "uniform", "flip"]
g_src = open(os.path.join(HERE, "sys_gain.py")).read(); g_src = g_src[:g_src.index("def fit(src):")]
w_src = open(os.path.join(HERE, "sys_w1.py")).read(); w_src = w_src[w_src.index("cl = lambda"):w_src.index("tk = sorted")]
def pop(base, sysfile, ab):
    s = g_src.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(base)).replace('"data/systems_stage1.json"', repr(sysfile)).replace('f"{B}/ab/*.npz"', 'f"{B}/%s/*.npz"' % ab)
    for k in ("base", "y", "goal", "sdo"): s = s.replace(f'{k}=z["{k}"]', f'{k}=z.get("{k}")')
    s = s.replace('ycf=z[f"ycf_{f}"]', 'ycf=z.get(f"ycf_{f}")'); assert s != g_src
    ns = {"__file__": os.path.join(HERE, "sys_gain.py")}; exec(s, ns); exec(w_src, ns)
    for v in ns["ALL"].values():      # an ensemble spread of exactly 0 gives log 0 in the inputs: floor at -30 (as scripts/sysimg_eval.py)
        for f in FAMS: v["fam"][f]["X"] = np.nan_to_num(np.asarray(v["fam"][f]["X"], dtype=np.float32), neginf=-30.0, posinf=30.0)
    SC = int(os.environ.get("SYSCTX", 0))      # A96: system-level context = medians over the system's queries of the six scale inputs of each family (factual logs and model only); 2 adds log2 H
    for sid, v in (ns["ALL"].items() if SC else ()):
        for f in FAMS:
            X = v["fam"][f]["X"]; c = np.nanmedian(X[:, :6], 0); c = np.concatenate([c, [np.log2(ns["SP"][sid]["H"])]]) if SC == 2 else c; v["fam"][f]["X"] = np.concatenate([X, np.tile(c.astype(np.float32), (len(X), 1))], 1)
    return ns
def extra(ns, sid, F, K1=3.0, KS=(10, 30, 100)):
    """control alpha = 0 (beta learned with alpha = 0: first step of the alternating fit) and target twins, as scripts/pop_score.py"""
    M, mb0 = F[0], F[5]; Sx = ns["ALL"][sid]; n = len(Sx["r"]); pr = np.random.default_rng(int(ns["SP"][sid]["seed"]) + 7).permutation(n); nt = min(2000, n // 2); te = pr[:nt]; pool = pr[nt:]; sse = {}; sst = 0.0; b0 = 0.0; sst_all = 0.0
    def addk(key, d, a_, b_): sse[key] = sse.get(key, 0.0) + float((d["tt"][te] - 2 * a_ * d["rt"][te] - 2 * b_ * d["ct"][te] + a_ ** 2 * d["rr"][te] + b_ ** 2 * d["cc"][te] + 2 * a_ * b_ * d["rc"][te]).sum())
    for f in FAMS:
        d = Sx["fam"][f]; al0, be0 = ns["pab"](M, d["X"]); sst += float(d["tt"][te].sum()); addk("k0", d, al0[te], be0[te]); pq = pool[:2000]; th0 = np.array([(al0[pq] * d["rr"][pq]).sum() / d["rr"][pq].sum(), (be0[pq] * d["cc"][pq]).sum() / d["cc"][pq].sum()])
        bb0 = np.clip(mb0.predict(d["X"]), 0, 1.5); b0 += float((d["tt"] - 2 * bb0 * d["ct"] + bb0 ** 2 * d["cc"]).sum()); sst_all += float(d["tt"].sum())
        for k in KS:
            i = pool[:k]; A = np.array([[d["rr"][i].sum(), d["rc"][i].sum()], [d["rc"][i].sum(), d["cc"][i].sum()]]); bb = np.array([d["rt"][i].sum(), d["ct"][i].sum()]); t_ = np.linalg.solve(A + 1e-12 * np.eye(2), bb); addk(f"target{k}", d, t_[0], t_[1])
            Lm = np.diag(np.diag(A)) * K1 / k; e_ = np.linalg.solve(A + Lm + 1e-12 * np.eye(2), bb + Lm @ th0); addk(f"prior+{k}", d, e_[0], e_[1])
    o = {k_: 1 - v / sst for k_, v in sse.items()}; o["ctrl_a0"] = 1 - b0 / sst_all; return o
def fit_all(ns, src):
    X, g = ns["gather"](src); xgb, P = ns["xgb"], ns["P"]; M = ns["fit_mean"](X, g); w = g["w"]
    mb1 = xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=w * g["cc"] + 1e-12); ma1 = xgb.XGBRegressor(**P).fit(X, np.clip((g["rt"] - g["rc"]) / (g["rr"] + 1e-12), -5, 5), sample_weight=w * g["rr"] + 1e-12)
    mb0 = xgb.XGBRegressor(**P).fit(X, np.clip(g["ct"] / (g["cc"] + 1e-12), -5, 5), sample_weight=w * g["cc"] + 1e-12)
    b1 = float((w * (g["ct"] - g["rc"])).sum() / (w * g["cc"]).sum()); A = np.array([[(w * g["rr"]).sum(), (w * g["rc"]).sum()], [(w * g["rc"]).sum(), (w * g["cc"]).sum()]]); th = np.linalg.solve(A, np.array([(w * g["rt"]).sum(), (w * g["ct"]).sum()]))
    return M, mb1, ma1, b1, th, mb0
def row(ns, i, F): return dict(**ns["one"](i, F[:5]), **extra(ns, i, F), gconst_ab=[float(F[4][0]), float(F[4][1])])
if __name__ == "__main__":
    VERS = os.environ.get("VERS", "physd feat state").split(); AB = dict(feat=(S, "ab_feat"), phys=(S, "ab_phys"), physd=(S, "ab_physd"), state=(S + "/state", "ab")); NP = int(os.environ.get("NP", 24))
    _sp = importlib.util.spec_from_file_location("sys_art", os.path.join(HERE, "sys_art.py")); sys_art = importlib.util.module_from_spec(_sp); sys.modules["sys_art"] = sys_art; _sp.loader.exec_module(sys_art)
    art = {}
    for ver in [v for v in VERS if v in ("physd", "state")]:      # ART first (multiprocessing before any GPU work); uses no source systems
        base, ab = AB[ver]; jobs = [(i[:-4], f"{base}/{ab}/{i}", f"{S}/data/{i[:-4]}/meta.npz") for i in sorted(os.listdir(f"{base}/{ab}")) if i.endswith(".npz") and ".tmp" not in i and os.path.exists(f"{S}/data/{i[:-4]}/meta.npz")]
        with multiprocessing.Pool(NP) as pool: art[ver] = {r["sys"]: r for r in pool.imap_unordered(sys_art.one, jobs)}
        print(ver, "ART", len(art[ver]), "errors", sum("error" in r for r in art[ver].values()), flush=True)
    src = pop(os.path.expanduser("~/cfrisk_data/sys1"), "data/systems_stage1.json", "ab"); F0 = fit_all(src, src["ids"]); print("state-population models fitted", flush=True)
    for ver in VERS:
        base, ab = AB[ver]; ns = pop(base, "data/systems_img.json", ab); ids, SP = ns["ids"], ns["SP"]; R = {i: dict(id=i, **{k: SP[i][k] for k in ("task", "behaviour", "disturbance", "strength", "H")}) for i in ids}
        tk = sorted({SP[i]["task"] for i in ids}); perm = np.random.default_rng(5).permutation(len(tk))
        for v in range(5):
            tgt = [i for i in ids if tk.index(SP[i]["task"]) in set(perm[k_] for k_ in range(len(tk)) if k_ % 5 == v)]; F = fit_all(ns, [i for i in ids if i not in tgt])
            for i in tgt: R[i]["task"] = SP[i]["task"]; R[i]["fold"] = v; R[i]["tasks"] = row(ns, i, F)
        for ax in ("behaviour", "H", "disturbance", "strength"):
            for val in sorted({SP[i][ax] for i in ids}, key=str):
                tgt = [i for i in ids if SP[i][ax] == val]; F = fit_all(ns, [i for i in ids if i not in tgt])
                for i in tgt: R[i][f"lovo_{ax}"] = ns["one"](i, F[:5])
        for i in ids:
            R[i]["transfer"] = row(ns, i, F0)
            if ver in art and i in art[ver] and "error" not in art[ver][i]: R[i]["art"] = {k: art[ver][i][k] for k in ("art", "rr", "const", "gain", "full", "sel")}
        open(os.path.join(ROOT, os.environ.get("OUT", "results/sysimg_main.jsonl")), "a").write(json.dumps(dict(exp="sysimg_main", version=ver, n_sys=len(ids), systems=list(R.values()))) + "\n")
        m = lambda k, part="tasks": float(np.median([R[i][part][k] for i in ids])); w = lambda k, part="tasks": int(sum(R[i][part]["full"] > R[i][part][k] for i in ids))
        print(f"{ver:5s} n={len(ids)} task folds: model {m('oi'):.3f} reuse {m('rr'):.3f} beta-only {m('a1_blearn'):.3f} alpha-only {m('alearn_b1'):.3f} constants {m('gconst'):.3f} prior {m('full'):.3f} best {m('oracle'):.3f} | prior > reuse {w('rr')} > constants {w('gconst')} > beta-only {w('a1_blearn')} | transfer: prior {m('full', 'transfer'):.3f} constants {m('gconst', 'transfer'):.3f} (> reuse {w('rr', 'transfer')})", flush=True)
