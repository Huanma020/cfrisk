"""Scoring script of PROTOCOL_PHYS.md (series P4): physical increments, prior trained on development systems only.
Targets: systems of TF under $TGT/{ab_phys,ab_physd,rho0,data}.  A target of task T is scored with the models trained on the
development systems of the four development task folds (tasks permuted with seed 0) that do not contain T.
Rows: model prediction, residual reuse, log-only disagreement rule (alpha = 1, beta = clip(1 - (e_c/|c|)^2, 0, 1)), two source
constants, source constants of the target's block length, trees on the eight system-level inputs only, learned alpha only, learned
beta only, TwinPrior, best constants on the target's twins (reference).  Criteria Q1-Q6 as in PROTOCOL_PHYS.md.
MODE=rehearse (default): any TF/TGT, writes results/phys_rehearse.jsonl.
MODE=sealed: TF must be data/systems_img_p4.json; runs ONCE (refuses if results/phys_score.jsonl exists, if a system is missing,
or without CFRISK_PHYS_SEALED=1).
env DEV (development base with ab_inc and ab_physd), TGT, TF."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
MODE = os.environ.get("MODE", "rehearse"); DEV = os.environ["DEV"]; TGT = os.environ["TGT"]; TF = os.environ.get("TF", "data/systems_img_p4.json"); FAMS = sm.FAMS
SPEC = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}; ST = {s["id"]: s for s in json.load(open(f"{ROOT}/{TF}"))}
if MODE == "sealed":
    OUT = f"{ROOT}/results/phys_score.jsonl"; assert TF == "data/systems_img_p4.json"; assert os.environ.get("CFRISK_PHYS_SEALED") == "1", "set CFRISK_PHYS_SEALED=1 (after the protocol commit)"; assert not os.path.exists(OUT), "series P4 already scored"
else: OUT = f"{ROOT}/results/phys_rehearse.jsonl"
os.makedirs(f"{TGT}/ab_inc", exist_ok=True); left = []
for sid in sorted(ST):
    if not (os.path.exists(f"{TGT}/ab_phys/{sid}.npz") and os.path.exists(f"{TGT}/rho0/{sid}.npy")): left.append((sid, "missing")); continue
    z = dict(np.load(f"{TGT}/ab_phys/{sid}.npz")); D = np.load(f"{TGT}/data/{sid}/meta.npz"); act = (D["nxt"] - D["obs"])[~D["is_test"]].std(0) > 1e-6; s1 = D["nxt"][D["ev"]][:, act]; sd = z["sd_d"]; rho0 = np.load(f"{TGT}/rho0/{sid}.npy") / sd
    if not all(np.isfinite(z[k].astype(np.float64)).all() for k in ["r"] + [f"t_{f}" for f in FAMS]): left.append((sid, "float16 overflow")); continue
    z["r"] = (z["r"].astype(np.float64) - (z["y"] - s1) / sd + rho0).astype(np.float32); z["y"] = s1.astype(z["y"].dtype)
    for f in FAMS: z[f"t_{f}"] = (z[f"t_{f}"].astype(np.float64) + rho0).astype(np.float32)
    np.savez(f"{TGT}/ab_inc/{sid}.npz", **z)
print("left out", left, flush=True)
if MODE == "sealed": assert not any(w == "missing" for _, w in left), "systems missing"
def consts(nd, src):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in src:
        for f in FAMS: d = nd["ALL"][i]["fam"][f]; w = 1.0 / (d["tt"].mean() + 1e-9); A += w * np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]); b += w * np.array([d["rt"].sum(), d["ct"].sum()])
    return np.linalg.solve(A, b)
def score(S, rule):
    sse = sst = 0.0
    for f in FAMS: d = S["fam"][f]; a_, b_ = rule(d); sse += float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum()); sst += float(d["tt"].sum())
    return 1 - sse / sst
cl = lambda v: np.clip(v, 0, 1.5); SYS8 = slice(10, 18); dis_b = lambda d: (1.0, np.clip(1 - np.exp(2 * d["X"][:, 4].astype(np.float64)), 0, 1))
def ci(d, tasks, nb=2000):
    d = np.array(d); T = sorted(set(tasks)); ix = {t: [j for j, x in enumerate(tasks) if x == t] for t in T}; rs = np.random.default_rng(0)
    b = [np.median(d[np.concatenate([ix[T[k]] for k in rs.choice(len(T), len(T))])]) for _ in range(nb)]; return float(np.median(d)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
KEYS = ("oi", "rr", "dis_beta", "const", "const_H", "sys8", "alpha_only", "beta_only", "full", "oracle"); RES = {}; t0 = time.time()
for ver in ("inc", "physd"):
    nd = sm.pop(DEV, "data/systems_img.json", "ab_" + ver); nt = sm.pop(TGT, TF, "ab_" + ver); ids = sorted(nd["ALL"]); tasks = sorted({SPEC[i]["task"] for i in SPEC}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}; R = {}
    for k in range(5):
        src = [i for i in ids if FOLD[SPEC[i]["task"]] != k]; F = sm.fit_all(nd, src); X, g = nd["gather"](src); ma, mb = nd["fit_mean"](X[:, SYS8], g); s8 = lambda d: (cl(ma.predict(d["X"][:, SYS8])), cl(mb.predict(d["X"][:, SYS8]))); th = consts(nd, src); hs = sorted({SPEC[i]["H"] for i in src}); thH = {h: consts(nd, [i for i in src if SPEC[i]["H"] == h]) for h in hs}
        for i in sorted(nt["ALL"]):
            if FOLD[ST[i]["task"]] != k: continue
            o = nt["one"](i, F[:5]); S = nt["ALL"][i]; R[i] = dict(oi=o["oi"], rr=o["rr"], alpha_only=o["alearn_b1"], beta_only=o["a1_blearn"], full=o["full"], oracle=o["oracle"], gconst=o["gconst"], const=score(S, lambda d: tuple(th)), const_H=score(S, lambda d: tuple(thH.get(ST[i]["H"], th))), sys8=score(S, s8), dis_beta=score(S, dis_b), H=ST[i]["H"], task=ST[i]["task"])
    RES[ver] = dict(n_dev=len(ids), per_sys=R); I = sorted(R); md = lambda J, kk: float(np.median([R[i][kk] for i in J]))
    for name, J in [("all", I)] + [(f"H={h}", [i for i in I if R[i]["H"] == h]) for h in sorted({R[i]["H"] for i in I})] + [("model>=0.4", [i for i in I if R[i]["oi"] >= 0.4])]:
        if J: print(f"{ver:5s} {name:10s} n={len(J):3d} " + " ".join(f"{kk} {md(J, kk):+.3f}" for kk in KEYS) + " | prior above: " + " ".join(f"{kk} {sum(R[i]['full'] > R[i][kk] for i in J)}" for kk in KEYS[:-2]), flush=True)
R = RES["inc"]["per_sys"]; I = sorted(R); tk = [R[i]["task"] for i in I]; d = lambda a, b, J=I: [R[i][a] - R[i][b] for i in J]; fr = lambda a, b, J: float(np.mean([R[i][a] > R[i][b] for i in J])) if J else float("nan")
LONG = [i for i in I if R[i]["H"] >= 8]; L16 = [i for i in I if R[i]["H"] >= 16]; SHORT = [i for i in I if R[i]["H"] <= 4]; C = {}
m, lo, hi = ci(d("full", "rr"), tk); C["Q1"] = dict(median_diff=m, ci=[lo, hi], share=fr("full", "rr", I), ok=bool(m >= 0.02 and fr("full", "rr", I) >= 0.75))
for q, b, thr in (("Q2", "const", 0.65), ("Q3", "const_H", 0.60), ("Q4", "dis_beta", 0.65)): m, lo, hi = ci(d("full", b), tk); C[q] = dict(against=b, median_diff=m, ci=[lo, hi], share=fr("full", b, I), ok=bool(fr("full", b, I) >= thr and lo > 0))
m = float(np.median(d("full", "rr", LONG))); C["Q5"] = dict(n=len(LONG), median_diff=m, share=fr("full", "rr", LONG), ok=bool(m >= 0.02 and fr("full", "rr", LONG) >= 0.70))
C["Q6"] = dict(n_long=len(L16), share_above_beta_only_long=fr("full", "beta_only", L16), n_short=len(SHORT), share_above_alpha_only_short=fr("full", "alpha_only", SHORT), ok=bool(fr("full", "beta_only", L16) >= 0.60 and fr("full", "alpha_only", SHORT) >= 0.60))
for q in C: print(q, "PASS" if C[q]["ok"] else "FAIL", json.dumps(C[q]))
print("all pass:", all(c["ok"] for c in C.values()))
with open(OUT, "a") as f: f.write(json.dumps(dict(mode=MODE, tf=TF, tgt=TGT, dev=DEV, left=left, criteria=C, res=RES, wall=time.time() - t0, time=time.strftime("%F %T"))) + "\n")
