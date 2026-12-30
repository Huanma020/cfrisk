"""Scoring of the sealed image series (PROTOCOL_IMG*.md, criteria I1-I6). The method is trained on development systems only
and applied unchanged to the sealed systems. A sealed system of task T is scored with models trained on the development
systems of the four development task folds that do not contain T (the folds of scripts/sysimg_main.py).
  MODE=rehearse (default): mechanics check on development systems only. Pseudo-sealed = development systems with an odd index,
      sources = development systems with an even index outside the target's task fold, pseudo "new values" = pseudo-sealed
      systems with H in {16, 32}. Writes results/img_rehearse.jsonl. Its numbers are development numbers, not a test.
  MODE=sealed: sealed dumps under $S3/{ab_physd,ab_feat,state/ab} and $S3/data/<id>/meta.npz, specification
      data/systems_img_s3.json; sources = all development systems outside the task fold. Runs ONCE: refuses if
      results/img_score.jsonl exists, if a sealed system is missing, or without CFRISK_IMG_SEALED=1.
Method pieces (unchanged code): scripts/sysimg_main.py pop / fit_all / row (TwinPrior with the system-level medians, SYSCTX=1;
residual reuse, model prediction, two source constants, learned beta only, learned alpha only, best constants, target twins,
control alpha = 0); the same without the system-level medians (reported); scripts/sys_art.py; gain head of scripts/sys_gain3.py
assembled as in scripts/sysimg_gain.py. env: SYSIMG (development base), S3 (sealed base), NP."""
import importlib.util, json, multiprocessing, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
MODE = os.environ.get("MODE", "rehearse"); assert MODE in ("rehearse", "sealed"); DEV = os.environ.get("SYSIMG", "/scratch/hmn2q_cfrisk/sysimg240"); S3 = os.environ.get("S3", "/scratch/hmn2q_cfrisk/s3")
os.environ["SYSIMG"] = DEV
import sysimg_main as sm
FAMS = sm.FAMS; DEVFILE = "data/systems_img.json"; S3FILE = "data/systems_img_s3.json"; AB = dict(physd="ab_physd", feat="ab_feat", state="ab")
base = lambda root, ver: root + "/state" if ver == "state" else root
if MODE == "sealed":
    OUT = os.path.join(ROOT, "results/img_score.jsonl"); assert os.environ.get("CFRISK_IMG_SEALED") == "1", "set CFRISK_IMG_SEALED=1 (after the protocol tag)"; assert not os.path.exists(OUT), "sealed image series already scored"
else: OUT = os.path.join(ROOT, "results/img_rehearse.jsonl")

def pops(ver, ctx):
    os.environ["SYSCTX"] = "1" if ctx else "0"; nd = sm.pop(base(DEV, ver), DEVFILE, AB[ver]); ns = sm.pop(base(S3, ver), S3FILE, AB[ver]) if MODE == "sealed" else nd; return nd, ns
nd, ns = pops("physd", True); dev = list(nd["ids"]); SPd = nd["SP"]; tk = sorted({SPd[i]["task"] for i in dev}); perm = np.random.default_rng(5).permutation(len(tk)); FOLD = {tk[perm[k]]: k % 5 for k in range(len(tk))}
if MODE == "sealed":
    SPEC = {s["id"]: s for s in json.load(open(os.path.join(ROOT, S3FILE)))}; T = sorted(ns["ids"]); assert sorted(SPEC) == T, f"sealed systems present {len(T)} of {len(SPEC)}"; assert not set(T) & set(dev)
    new = [i for i in T if SPEC[i]["group"] == "new"]; srcs = lambda v: [i for i in dev if FOLD[SPd[i]["task"]] != v]
else:
    SPEC = SPd; T = [i for i in dev if int(i[3:]) % 2 == 1]; new = [i for i in T if SPd[i]["H"] in (16, 32)]; srcs = lambda v: [i for i in dev if FOLD[SPd[i]["task"]] != v and int(i[3:]) % 2 == 0]
assert all(SPEC[i]["task"] in FOLD for i in T); TF = {v: [i for i in T if FOLD[SPEC[i]["task"]] == v] for v in range(5)}
print(MODE, "development", len(dev), "targets", len(T), "new", len(new), "sources per fold", [len(srcs(v)) for v in range(5)], flush=True)
# ---- ART first (multiprocessing before GPU work); needs no source systems
_sp = importlib.util.spec_from_file_location("sys_art", os.path.join(HERE, "sys_art.py")); sys_art = importlib.util.module_from_spec(_sp); sys.modules["sys_art"] = sys_art; _sp.loader.exec_module(sys_art)
troot = S3 if MODE == "sealed" else DEV
with multiprocessing.Pool(int(os.environ.get("NP", 16))) as pool: ART = {r["sys"]: r for r in pool.imap_unordered(sys_art.one, [(i, f"{troot}/ab_physd/{i}.npz", f"{troot}/data/{i}/meta.npz") for i in T])}
assert not [i for i in T if "error" in ART[i]], [ART[i] for i in T if "error" in ART[i]][:3]; print("ART done", len(ART), flush=True)
PS = {i: dict(spec=SPEC[i], fold=FOLD[SPEC[i]["task"]], art={k: ART[i][k] for k in ("art", "rr", "const", "gain", "full", "sel")}) for i in T}
# ---- coefficient level
for ver, ctx, key in (("physd", True, "physd"), ("physd", False, "physd_noctx"), ("feat", True, "feat"), ("state", True, "state")):
    if key != "physd": nd, ns = pops(ver, ctx)
    for v in range(5):
        if not TF[v]: continue
        F = sm.fit_all(nd, srcs(v))
        for i in TF[v]: PS[i][key] = sm.row(ns, i, F) if key == "physd" else ns["one"](i, F[:5])
    print(key, "scored", flush=True)
assert max(abs(PS[i]["art"]["rr"] - PS[i]["physd"]["rr"]) for i in T) < 1e-6, "ART and coefficient-level residual reuse disagree"
# ---- gain level (gain head), assembled as scripts/sysimg_gain.py with the system-level medians
g = open(os.path.join(HERE, "sys_gain.py")).read(); g = g[:g.index("def evals(sid, M):")]; n0 = g
g = g.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(DEV)).replace('"data/systems_stage1.json"', repr(DEVFILE)).replace('f"{B}/ab/*.npz"', 'f"{B}/ab_physd/*.npz"'); assert g != n0
h = open(os.path.join(HERE, "sys_gain3.py")).read(); a_ = h.index("src_ = open("); b_ = h.index("\n", a_); h = h[:a_] + h[b_:]; h = h[:h.index("splits = [")]
G = {"__file__": os.path.join(HERE, "sys_gain3.py"), "__name__": "img_score"}; exec(g, G)
if MODE == "sealed":
    for i in T: G["ALL"][i] = G["load"](f"{S3}/ab_physd/{i}.npz"); G["SP"][i] = SPEC[i]
for _v in G["ALL"].values():
    for _f in FAMS: _X = np.nan_to_num(np.asarray(_v["fam"][_f]["X"], dtype=np.float32), neginf=-30.0, posinf=30.0); _v["fam"][_f]["X"] = np.concatenate([_X, np.tile(np.nanmedian(_X[:, :6], 0).astype(np.float32), (len(_X), 1))], 1)
exec(h, G); MET = G["MET"]
for v in range(5):
    if not TF[v]: continue
    M2 = G["fit2"](srcs(v))
    for i in TF[v]:
        R = G["evals"](i, M2); o = {}
        for k in MET:
            for key in ("ope_", "rm_", "sp_", "au_"): o[key + k] = float(np.nanmean([R[f][key + k] for f in FAMS]))
            o["cap_" + k] = R["sel"][k] / (R["sel"]["oracle"] + 1e-12); o["caps_" + k] = R["sel"][k + "_stay"] / (R["sel"]["oracle_stay"] + 1e-12)
        PS[i]["gain"] = o
print("gain level scored", flush=True)
# ---- criteria
def tci(I, f, nb=2000):
    v = np.array([f(PS[i]) for i in I]); tks = sorted({SPEC[i]["task"] for i in I}); ix = {t: [j for j, i in enumerate(I) if SPEC[i]["task"] == t] for t in tks}; rs = np.random.default_rng(0)
    b = [np.median(v[np.concatenate([ix[tks[k]] for k in rs.choice(len(tks), len(tks))])]) for _ in range(nb)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
md = lambda I, f: float(np.median([f(PS[i]) for i in I])); share = lambda I, f: float(np.mean([bool(f(PS[i])) for i in I])); C = {}
d1 = md(T, lambda q: q["physd"]["full"] - q["physd"]["rr"]); s1 = share(T, lambda q: q["physd"]["full"] > q["physd"]["rr"]); C["I1"] = dict(median_diff=d1, share_above_rr=s1, thresholds=[0.03, 0.85], passed=bool(d1 >= 0.03 and s1 >= 0.85))
s2 = share(T, lambda q: q["physd"]["full"] > q["physd"]["gconst"]); c2 = tci(T, lambda q: q["physd"]["full"] - q["physd"]["gconst"]); C["I2"] = dict(share_above_constants=s2, median_diff=md(T, lambda q: q["physd"]["full"] - q["physd"]["gconst"]), ci=c2, thresholds=[0.70, "ci excludes 0"], passed=bool(s2 >= 0.70 and c2[0] > 0))
d3 = md(new, lambda q: q["physd"]["full"] - q["physd"]["rr"]); s3 = share(new, lambda q: q["physd"]["full"] > q["physd"]["rr"]); C["I3"] = dict(n=len(new), median_diff=d3, share_above_rr=s3, thresholds=[0.02, 0.80], passed=bool(d3 >= 0.02 and s3 >= 0.80))
a4 = share(T, lambda q: q["feat"]["full"] > q["feat"]["rr"]); b4 = share(T, lambda q: q["feat"]["full"] > q["feat"]["gconst"]); C["I4"] = dict(share_above_rr=a4, share_above_constants=b4, thresholds=[0.95, 0.85], passed=bool(a4 >= 0.95 and b4 >= 0.85))
I5 = [i for i in T if PS[i]["physd"]["oracle"] - PS[i]["physd"]["rr"] > 0.01]; g5 = md(I5, lambda q: (q["physd"]["full"] - q["physd"]["rr"]) / (q["physd"]["oracle"] - q["physd"]["rr"])); C["I5"] = dict(n=len(I5), median_gap_closed=g5, threshold=0.60, passed=bool(g5 >= 0.60))
s6 = share(T, lambda q: q["gain"]["cap_gh"] > q["gain"]["cap_rr"]); C["I6"] = dict(selection_above_rr=s6, threshold=0.65, passed=bool(s6 >= 0.65))
# ---- reported without thresholds
REP = dict(medians={sp: {k: md(T, lambda q: q[sp][k]) for k in ("oi", "rr", "a1_blearn", "alearn_b1", "gconst", "full", "oracle")} for sp in ("physd", "physd_noctx", "feat", "state")}, above={}, by_axis={}, gain={}, few={})
for sp in ("physd", "physd_noctx", "feat", "state"): REP["above"][sp] = {k: int(sum(PS[i][sp]["full"] > PS[i][sp][k] for i in T)) for k in ("oi", "rr", "a1_blearn", "alearn_b1", "gconst", "oracle")}
REP["art"] = dict(median=md(T, lambda q: q["art"]["art"]), prior_above=int(sum(PS[i]["physd"]["full"] > PS[i]["art"]["art"] for i in T)), art_above_rr=int(sum(PS[i]["art"]["art"] > PS[i]["art"]["rr"] for i in T)))
REP["ctx_vs_noctx"] = dict(ctx_above_noctx=int(sum(PS[i]["physd"]["full"] > PS[i]["physd_noctx"]["full"] for i in T)), noctx_above_rr=int(sum(PS[i]["physd_noctx"]["full"] > PS[i]["physd_noctx"]["rr"] for i in T)))
REP["few"] = {k: md(T, lambda q: q["physd"][k]) for k in ("k0", "target10", "prior+10", "target30", "prior+30", "target100", "prior+100", "ctrl_a0")}
REP["gain"] = {k: md(T, lambda q: q["gain"][k]) for k in ("rm_rr", "rm_abr", "rm_gh", "sp_rr", "sp_avg", "sp_gh", "au_rr", "au_gh", "cap_rr", "cap_abr", "cap_gh", "caps_rr", "caps_gh")}
REP["gain"]["ratio_gh"] = md(T, lambda q: q["gain"]["ope_gh"] / (q["gain"]["ope_rr"] + 1e-12)); REP["gain"]["ratio_abr"] = md(T, lambda q: q["gain"]["ope_abr"] / (q["gain"]["ope_rr"] + 1e-12)); REP["gain"]["rmse_gh_below_rr"] = share(T, lambda q: q["gain"]["rm_gh"] < q["gain"]["rm_rr"])
for ax in ("group", "behaviour", "disturbance", "strength", "H"):
    for v in sorted({SPEC[i].get(ax, "dev") for i in T}, key=str):
        I = [i for i in T if SPEC[i].get(ax, "dev") == v]; REP["by_axis"][f"{ax}={v}"] = dict(n=len(I), rr=md(I, lambda q: q["physd"]["rr"]), gconst=md(I, lambda q: q["physd"]["gconst"]), prior=md(I, lambda q: q["physd"]["full"]), oracle=md(I, lambda q: q["physd"]["oracle"]),
            above_rr=int(sum(PS[i]["physd"]["full"] > PS[i]["physd"]["rr"] for i in I)), above_const=int(sum(PS[i]["physd"]["full"] > PS[i]["physd"]["gconst"] for i in I)), cap_rr=md(I, lambda q: q["gain"]["cap_rr"]), cap_gh=md(I, lambda q: q["gain"]["cap_gh"]), ratio_gh=md(I, lambda q: q["gain"]["ope_gh"] / (q["gain"]["ope_rr"] + 1e-12)))
git = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
open(OUT, "a").write(json.dumps(dict(exp="img_score", mode=MODE, git=git, git_dirty=dirty, n_dev=len(dev), n_targets=len(T), criteria=C, report=REP, per_sys=PS)) + "\n"); print("written", OUT)
print(json.dumps(C, indent=1)); print(json.dumps({k: REP[k] for k in REP if k != "by_axis"}, indent=1))
for k, v in REP["by_axis"].items(): print(f"  {k:22s} n={v['n']:3d} rr {v['rr']:.3f} const {v['gconst']:.3f} prior {v['prior']:.3f} best {v['oracle']:.3f} above rr {v['above_rr']:3d} above const {v['above_const']:3d} | gain head: select {v['cap_rr']:.3f}->{v['cap_gh']:.3f} ratio {v['ratio_gh']:.2f}")
