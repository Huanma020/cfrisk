"""Scoring of the sealed series (PROTOCOL_POP.md, criteria P1-P7). The frozen method is trained once on development
systems only and applied unchanged to the sealed systems.
  MODE=rehearse (default): mechanics check on development systems only. Pseudo-sealed S1 = development task fold 0 (sources:
      the other Meta-World development systems), pseudo "new values" = its systems with H = 8, pseudo-S2 = the 63 development
      ManiSkill systems. Writes results/pop_rehearse.jsonl. Its numbers are development numbers, not a test.
  MODE=sealed: S1 = ~/cfrisk_data/pop/s1/ab (data/systems_pop_s1.json), S2 = ~/cfrisk_data/pop/s2/ab (data/systems_pop_s2.json),
      sources M = all 240 Meta-World development systems (variant M+S: plus the 63 ManiSkill development systems, reported
      without thresholds). Runs ONCE: refuses if results/pop_score.jsonl exists, if a sealed system is missing, or without
      CFRISK_POP_SEALED=1. Writes results/pop_score.jsonl (per-system values and the verdict of every criterion).
Method pieces (unchanged code): mean model scripts/sys_gain.py fit_mean on all sources (12 inputs, clip [0, 1.5]); spread and
gain head scripts/sys_gain3.py fit2; controls of scripts/sys_eval.py (alpha fixed to 0; surprise permuted within each source
system and family) with the same inputs; two global source constants as scripts/sys_xeng.py consts; factual calibration slope
as scripts/sys_factual.py (alpha = 1, beta = clip(core_slope, 0, 1.5)); with target twins: scripts/sys_fewshot.py, K1 = 3.
Amendment 2 (after the tag, before the scoring; reported without thresholds, P1-P7 untouched): "beta only" = alpha fixed to 1,
beta(x) learned on the sources exactly as a1_blearn of scripts/sys_w1.py (and its per-family best beta as upper reference);
ART = scripts/sys_art.py `one` per target system (needs no source systems; default k = 128). Both go to "added" per system
and to report["added_comparisons"]."""
import json, os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); src_ = open(os.path.join(HERE, "sys_gain3.py")).read(); exec(src_[:src_.index("splits = [")])
MODE = os.environ.get("MODE", "rehearse"); assert MODE in ("rehearse", "sealed"); L = lambda p: json.load(open(os.path.join(ROOT, p)))
PATH = {i: f"{B}/ab/{i}.npz" for i in ids}; mw = list(ids); SPEC = dict(SP)
def add(folder, specfile, need_all):
    spec = {s["id"]: s for s in L(specfile)}; got = []
    for i in sorted(spec):
        p = os.path.expanduser(f"{folder}/{i}.npz")
        if os.path.exists(p): ALL[i] = load(p); PATH[i] = p; SPEC[i] = spec[i]; got.append(i)
    assert not need_all or len(got) == len(spec), f"{folder}: {len(got)} of {len(spec)} systems present"
    return got
ms_dev = add("~/cfrisk_data/sysms/ab", "data/systems_ms.json", True)
if MODE == "sealed":
    OUT = os.path.join(ROOT, "results/pop_score.jsonl"); assert os.environ.get("CFRISK_POP_SEALED") == "1", "set CFRISK_POP_SEALED=1 (after the tag pop-protocol-1)"; assert not os.path.exists(OUT), "sealed series already scored"
    S1 = add("~/cfrisk_data/pop/s1/ab", "data/systems_pop_s1.json", True); S2 = add("~/cfrisk_data/pop/s2/ab", "data/systems_pop_s2.json", True); srcM = mw; new = [i for i in S1 if SPEC[i]["group"] == "new"]
else:
    OUT = os.path.join(ROOT, "results/pop_rehearse.jsonl"); tk = sorted({SP[i]["task"] for i in mw}); perm = np.random.default_rng(5).permutation(len(tk)); f0 = {tk[perm[k]] for k in range(len(tk)) if k % 5 == 0}
    S1 = [i for i in mw if SP[i]["task"] in f0]; srcM = [i for i in mw if i not in S1]; S2 = ms_dev; new = [i for i in S1 if SP[i]["H"] == 8]
print(MODE, "sources", len(srcM), "S1", len(S1), "new", len(new), "S2", len(S2), flush=True)
import importlib.util, multiprocessing
_sp = importlib.util.spec_from_file_location("sys_art", os.path.join(HERE, "sys_art.py")); sys_art = importlib.util.module_from_spec(_sp); sys.modules["sys_art"] = sys_art; _sp.loader.exec_module(sys_art)
with multiprocessing.Pool(int(os.environ.get("NP", 30))) as _pool: ART = {r["sys"]: r for r in _pool.imap_unordered(sys_art.one, [(i, PATH[i], PATH[i].replace("/ab/", "/data/")) for i in S1 + S2])}
assert not [i for i in S1 + S2 if "error" in ART[i]], [ART[i] for i in S1 + S2 if "error" in ART[i]][:3]; print("ART done", len(ART), flush=True)

def consts(src):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in src:
        for f in FAMS:
            d = ALL[i]["fam"][f]; w = 1.0 / (d["tt"].mean() + 1e-9); A += w * np.array([[d["rr"].mean(), d["rc"].mean()], [d["rc"].mean(), d["cc"].mean()]]); b += w * np.array([d["rt"].mean(), d["ct"].mean()])
    return np.linalg.solve(A, b)
def fit_ctrl(src, mode, seed=17):
    """Controls of sys_eval.py with the inputs of the mean model: b0 (alpha = 0, beta fitted once), shuf (r permuted in training)."""
    g_ = np.random.default_rng(seed); Xs, G = [], {k: [] for k in ["rr", "cc", "rc", "rt", "ct", "w"]}
    for sid in src:
        z = np.load(PATH[sid]); m = z["active"]; r = z["r"][:, m].astype(np.float64)
        for f in FAMS:
            d = ALL[sid]["fam"][f]; i = g_.choice(len(d["rr"]), min(NSUB, len(d["rr"])), replace=False); Xs.append(d["X"][i]); c = d["c"][i]
            if mode == "shuf": t = z[f"t_{f}"][:, m].astype(np.float64)[i]; rs = r[g_.permutation(i)]; G["rr"].append((rs * rs).sum(1)); G["rc"].append((rs * c).sum(1)); G["rt"].append((rs * t).sum(1))
            else:
                for k in ["rr", "rc", "rt"]: G[k].append(d[k][i])
            G["cc"].append(d["cc"][i]); G["ct"].append(d["ct"][i]); G["w"].append(np.full(len(i), 1.0 / (d["tt"].mean() + 1e-9)))
    X = np.concatenate(Xs); g = {k: np.concatenate(v) for k, v in G.items()}; al = np.zeros(len(X)); ma = None
    for it in range(1 if mode == "b0" else 3):
        mb = xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - al * g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=g["w"] * g["cc"] + 1e-12); be = mb.predict(X)
        if mode != "b0": ma = xgb.XGBRegressor(**P).fit(X, np.clip((g["rt"] - be * g["rc"]) / (g["rr"] + 1e-12), -5, 5), sample_weight=g["w"] * g["rr"] + 1e-12); al = ma.predict(X)
    return ma, mb
def state(sid, M, gc, Mb0, Msh):
    z = np.load(PATH[sid]); slope = float(np.clip(z["ctx"][list(z["ctx_names"]).index("core_slope")], 0, 1.5)); num = {}; sst = 0.0
    for f in FAMS:
        d = ALL[sid]["fam"][f]; X = d["X"]; al, be = pab(M, X); sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
        th = np.linalg.solve(np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]) + 1e-12 * np.eye(2), np.array([d["rt"].sum(), d["ct"].sum()]))
        for k, v in (("oi", sse(0, 1)), ("rr", sse(1, 1)), ("prior", sse(al, be)), ("gconst", sse(*gc)), ("slope", sse(1, slope)), ("b0", sse(0, np.clip(Mb0[1].predict(X), 0, 1.5))), ("shuf", sse(*pab(Msh, X))), ("oracle", sse(*th))): num[k] = num.get(k, 0.0) + v
        sst += float(d["tt"].sum())
    return {k: 1 - v / sst for k, v in num.items()}
def fewshot(sid, M, KS=(10, 30, 100), K1=3.0):
    S = ALL[sid]; n = len(S["r"]); pr = np.random.default_rng(int(SPEC[sid]["seed"]) + 7).permutation(n); nt = min(2000, n // 2); te = pr[:nt]; pool = pr[nt:]; sse = {}; sst = 0.0
    def addk(key, d, a_, b_): sse[key] = sse.get(key, 0.0) + float((d["tt"][te] - 2 * a_ * d["rt"][te] - 2 * b_ * d["ct"][te] + a_ ** 2 * d["rr"][te] + b_ ** 2 * d["cc"][te] + 2 * a_ * b_ * d["rc"][te]).sum())
    for f in FAMS:
        d = S["fam"][f]; al0, be0 = pab(M, d["X"]); sst += float(d["tt"][te].sum()); addk("k0", d, al0[te], be0[te]); pq = pool[:2000]; th0 = np.array([(al0[pq] * d["rr"][pq]).sum() / d["rr"][pq].sum(), (be0[pq] * d["cc"][pq]).sum() / d["cc"][pq].sum()])
        for k in KS:
            i = pool[:k]; A = np.array([[d["rr"][i].sum(), d["rc"][i].sum()], [d["rc"][i].sum(), d["cc"][i].sum()]]); bb = np.array([d["rt"][i].sum(), d["ct"][i].sum()]); t_ = np.linalg.solve(A + 1e-12 * np.eye(2), bb); addk(f"target{k}", d, t_[0], t_[1])
            Lm = np.diag(np.diag(A)) * K1 / k; e_ = np.linalg.solve(A + Lm + 1e-12 * np.eye(2), bb + Lm @ th0); addk(f"prior+{k}", d, e_[0], e_[1])
    return {k_: 1 - v / sst for k_, v in sse.items()}
def gains(sid, M2):
    R = evals(sid, M2); o = {}
    for k in MET:
        for key in ("ope_", "rm_", "sp_", "au_"): o[key + k] = float(np.nanmean([R[f][key + k] for f in FAMS]))
        o["cap_" + k] = R["sel"][k] / (R["sel"]["oracle"] + 1e-12); o["caps_" + k] = R["sel"][k + "_stay"] / (R["sel"]["oracle_stay"] + 1e-12)
    return o

def fit_b1(X, g):   # as scripts/sys_w1.py: alpha = 1, beta(x) learned, on the same source rows as the mean model
    return xgb.XGBRegressor(**P).fit(X, np.clip((g["ct"] - g["rc"]) / (g["cc"] + 1e-12), -5, 5), sample_weight=g["w"] * g["cc"] + 1e-12)
def added(sid, mb1):
    num = {"beta_only": 0.0, "beta_only_best": 0.0}; sst = 0.0
    for f in FAMS:
        d = ALL[sid]["fam"][f]; sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
        num["beta_only"] += sse(1, np.clip(mb1.predict(d["X"]), 0, 1.5)); num["beta_only_best"] += sse(1, float((d["ct"] - d["rc"]).sum() / d["cc"].sum())); sst += float(d["tt"].sum())
    o = {k: 1 - v / sst for k, v in num.items()}; o.update(art=ART[sid]["art"], art_rr=ART[sid]["rr"], art_best3=max(ART[sid][c] for c in ("const", "gain", "full")), art_sel=ART[sid]["sel"]); return o
XG = gather(srcM); M = fit_mean(*XG); gc = consts(srcM); Mb0 = fit_ctrl(srcM, "b0"); Msh = fit_ctrl(srcM, "shuf"); M2 = fit2(srcM); print("models fitted", flush=True)
Mb1 = fit_b1(*XG); PS = {i: dict(spec=SPEC[i], state=state(i, M, gc, Mb0, Msh), few=fewshot(i, M), gain=gains(i, M2), added=added(i, Mb1)) for i in S1 + S2}
assert max(abs(PS[i]["added"]["art_rr"] - PS[i]["state"]["rr"]) for i in S1 + S2) < 1e-6, "ART and state-level residual reuse disagree"
med = lambda ids_, k, part="state": float(np.median([PS[i][part][k] for i in ids_])); share = lambda ids_, fn: float(np.mean([fn(PS[i]) for i in ids_])); C = {}
def p1(ids_, dthr, sthr):
    d = med(ids_, "prior") - med(ids_, "rr"); s = share(ids_, lambda q: q["state"]["prior"] > q["state"]["rr"]); return dict(diff_of_medians=d, median_of_diffs=float(np.median([PS[i]["state"]["prior"] - PS[i]["state"]["rr"] for i in ids_])), share_above_rr=s, thresholds=[dthr, sthr], passed=bool(d >= dthr and s >= sthr))
C["P1"] = p1(S1, 0.10, 0.75)
gap = (med(S1, "prior") - med(S1, "rr")) / (med(S1, "oracle") - med(S1, "rr")); C["P2"] = dict(gap_closed=float(gap), threshold=0.60, passed=bool(gap >= 0.60))
a_, b_ = share(S1, lambda q: q["state"]["prior"] > q["state"]["gconst"]), share(S1, lambda q: q["state"]["prior"] > q["state"]["slope"]); C["P3"] = dict(above_constants=a_, above_slope=b_, thresholds=[0.60, 0.70], passed=bool(a_ >= 0.60 and b_ >= 0.70))
a_ = share(S1, lambda q: q["state"]["prior"] > q["state"]["b0"] and q["state"]["prior"] > q["state"]["shuf"]); C["P4"] = dict(above_both_controls=a_, above_b0=share(S1, lambda q: q["state"]["prior"] > q["state"]["b0"]), above_shuf=share(S1, lambda q: q["state"]["prior"] > q["state"]["shuf"]), threshold=0.80, passed=bool(a_ >= 0.80))
a_ = share(S1, lambda q: q["gain"]["rm_gh"] < q["gain"]["rm_rr"]); b_ = float(np.median([PS[i]["gain"]["ope_gh"] / (PS[i]["gain"]["ope_rr"] + 1e-12) for i in S1])); c_ = share(S1, lambda q: q["gain"]["cap_gh"] > q["gain"]["cap_rr"])
C["P5"] = dict(rmse_below_rr=a_, mean_gain_error_ratio=b_, selection_above_rr=c_, thresholds=[0.80, 0.90, 0.65], passed=bool(a_ >= 0.80 and b_ <= 0.90 and c_ >= 0.65))
C["P6"] = p1(new, 0.05, 0.65); a_ = share(S2, lambda q: q["state"]["prior"] > q["state"]["rr"]); C["P7"] = dict(share_above_rr=a_, threshold=0.65, passed=bool(a_ >= 0.65))
# ---- reported without thresholds
REP = dict(S1_medians={k: med(S1, k) for k in ("oi", "rr", "prior", "gconst", "slope", "b0", "shuf", "oracle")}, S2_medians={k: med(S2, k) for k in ("oi", "rr", "prior", "gconst", "oracle")}, by_axis={}, gain={}, few={})
for ax in ("group", "behaviour", "disturbance", "strength", "obs_noise", "H", "wm"):
    for v in sorted({SPEC[i].get(ax, "dev") for i in S1}, key=str):
        I = [i for i in S1 if SPEC[i].get(ax, "dev") == v]; REP["by_axis"][f"{ax}={v}"] = dict(n=len(I), rr=med(I, "rr"), prior=med(I, "prior"), oracle=med(I, "oracle"), above_rr=int(sum(PS[i]["state"]["prior"] > PS[i]["state"]["rr"] for i in I)),
            gh_rmse_below_rr=int(sum(PS[i]["gain"]["rm_gh"] < PS[i]["gain"]["rm_rr"] for i in I)), gh_ratio=float(np.median([PS[i]["gain"]["ope_gh"] / (PS[i]["gain"]["ope_rr"] + 1e-12) for i in I])), cap_rr=med(I, "cap_rr", "gain"), cap_gh=med(I, "cap_gh", "gain"))
for nm, I in (("S1", S1), ("S2", S2)):
    REP["gain"][nm] = {k: med(I, k, "gain") for k in ("rm_rr", "rm_abr", "rm_gh", "sp_rr", "sp_gh", "au_rr", "au_gh", "cap_rr", "cap_abr", "cap_gh", "caps_rr", "caps_gh")}; REP["gain"][nm]["ratio_abr"] = float(np.median([PS[i]["gain"]["ope_abr"] / (PS[i]["gain"]["ope_rr"] + 1e-12) for i in I])); REP["gain"][nm]["ratio_gh"] = float(np.median([PS[i]["gain"]["ope_gh"] / (PS[i]["gain"]["ope_rr"] + 1e-12) for i in I]))
    REP["few"][nm] = {k: med(I, k, "few") for k in PS[I[0]]["few"]}
REP["added_comparisons"] = {}
for nm, I in (("S1", S1), ("S1_new", new), ("S2", S2)):
    pr = np.array([PS[i]["state"]["prior"] for i in I]); o = dict(n=len(I), rr=med(I, "rr"), prior=med(I, "prior"))
    for k in ("beta_only", "beta_only_best", "art", "art_best3"):
        v = np.array([PS[i]["added"][k] for i in I]); o[k] = float(np.median(v)); o[f"prior_above_{k}"] = int((pr > v).sum()); o[f"prior_minus_{k}_diff_of_medians"] = float(np.median(pr) - np.median(v)); o[f"prior_minus_{k}_median_of_diffs"] = float(np.median(pr - v))
    o["beta_only_above_rr"] = int(sum(PS[i]["added"]["beta_only"] > PS[i]["state"]["rr"] for i in I)); o["art_above_rr"] = int(sum(PS[i]["added"]["art"] > PS[i]["state"]["rr"] for i in I)); REP["added_comparisons"][nm] = o
if True:   # variant M+S: sources plus the 63 ManiSkill development systems (state level only; in the rehearsal this overlaps pseudo-S2 and only checks the mechanics)
    Mx = fit_mean(*gather(srcM + ms_dev)); gx = consts(srcM + ms_dev); V = {i: state(i, Mx, gx, Mb0, Msh) for i in S1 + S2}
    REP["variant_M+S"] = {nm: dict(rr=float(np.median([V[i]["rr"] for i in I])), prior=float(np.median([V[i]["prior"] for i in I])), gconst=float(np.median([V[i]["gconst"] for i in I])), above_rr=int(sum(V[i]["prior"] > V[i]["rr"] for i in I)), n=len(I)) for nm, I in (("S1", S1), ("S2", S2))}
import subprocess
git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
open(OUT, "a").write(json.dumps(dict(exp="pop_score", mode=MODE, git=git, git_dirty=dirty, n_src=len(srcM), criteria=C, report=REP, per_sys=PS)) + "\n"); print("written", OUT)
print(json.dumps(C, indent=1)); print(json.dumps({k: REP[k] for k in REP if k != "by_axis"}, indent=1))
for k, v in REP["by_axis"].items(): print(f"  {k:22s} n={v['n']:3d} rr {v['rr']:.3f} prior {v['prior']:.3f} best {v['oracle']:.3f} above rr {v['above_rr']:3d} | gain head: rmse wins {v['gh_rmse_below_rr']:3d} ratio {v['gh_ratio']:.2f} select {v['cap_rr']:.3f}->{v['cap_gh']:.3f}")
