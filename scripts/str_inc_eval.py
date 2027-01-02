"""A114 in physical increments: the 80 long-block systems scored with the prior trained on the 296 development systems in
that space (scripts/sysimg_clean_inc.py); a target is scored with the model of the development task fold that leaves its
task out.  Needs $TGT/{ab_phys,ab_physd,rho0,data}.  usage: TGT=/var/tmp/cfrisk/imgstr python scripts/str_inc_eval.py
-> results/str_inc_eval.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
DEV = os.environ.get("CLEAN_OUT", "/var/tmp/cfrisk/sysimg340_clean") + "_inc"; TGT = os.environ["TGT"]; TF = "data/systems_img_str.json"; FAMS = sm.FAMS; SPEC = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}; ST = {s["id"]: s for s in json.load(open(f"{ROOT}/{TF}"))}
os.makedirs(f"{TGT}/ab_inc", exist_ok=True); left = []
for sid in sorted(ST):
    if not (os.path.exists(f"{TGT}/ab_phys/{sid}.npz") and os.path.exists(f"{TGT}/rho0/{sid}.npy")): left.append(sid); continue
    z = dict(np.load(f"{TGT}/ab_phys/{sid}.npz")); D = np.load(f"{TGT}/data/{sid}/meta.npz"); act = (D["nxt"] - D["obs"])[~D["is_test"]].std(0) > 1e-6; s1 = D["nxt"][D["ev"]][:, act]; sd = z["sd_d"]; rho0 = np.load(f"{TGT}/rho0/{sid}.npy") / sd
    if not all(np.isfinite(z[k].astype(np.float64)).all() for k in ["r"] + [f"t_{f}" for f in FAMS]): left.append(sid); continue
    z["r"] = (z["r"].astype(np.float64) - (z["y"] - s1) / sd + rho0).astype(np.float32); z["y"] = s1.astype(z["y"].dtype)
    for f in FAMS: z[f"t_{f}"] = (z[f"t_{f}"].astype(np.float64) + rho0).astype(np.float32)
    np.savez(f"{TGT}/ab_inc/{sid}.npz", **z)
print("left out", left, flush=True); OUT = {}
for ver in ("inc", "physd"):
    nd = sm.pop(DEV, "data/systems_img.json", "ab_" + ver); nt = sm.pop(TGT, TF, "ab_" + ver); ids = sorted(nd["ALL"]); tasks = sorted({SPEC[i]["task"] for i in ids}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}; R = {}
    for k in range(5):
        F = sm.fit_all(nd, [i for i in ids if FOLD[SPEC[i]["task"]] != k])
        for i in sorted(nt["ALL"]):
            if FOLD[ST[i]["task"]] == k: R[i] = nt["one"](i, F[:5])
    OUT[ver] = R; json.dump(OUT, open(f"{ROOT}/results/str_inc_eval.json", "w")); I = sorted(R); KS = ("oi", "rr", "gconst", "alearn_b1", "a1_blearn", "full", "oracle"); md = lambda J, kk: float(np.median([R[i][kk] for i in J]))
    for name, J in [("all", I), ("H=16", [i for i in I if ST[i]["H"] == 16]), ("H=32", [i for i in I if ST[i]["H"] == 32]), ("model>=0.4", [i for i in I if R[i]["oi"] >= 0.4]), ("model<0.4", [i for i in I if R[i]["oi"] < 0.4])]:
        if J: print(f"{ver:6s} {name:10s} n={len(J):3d} " + " ".join(f"{kk} {md(J, kk):+.3f}" for kk in KS) + f" | prior>reuse {sum(R[i]['full'] > R[i]['rr'] for i in J)} prior>const {sum(R[i]['full'] > R[i]['gconst'] for i in J)} prior>a-only {sum(R[i]['full'] > R[i]['alearn_b1'] for i in J)} b-only>reuse {sum(R[i]['a1_blearn'] > R[i]['rr'] for i in J)} diff_rr {np.median([R[i]['full'] - R[i]['rr'] for i in J]):+.3f}", flush=True)
