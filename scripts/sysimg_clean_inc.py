"""A116, increment version: the model predicts a change (readout of the predicted frame minus readout of the starting
frame) and the logged and twin outcomes are the true changes of the simulator state.  r = true logged increment - predicted
increment, t likewise for the twin; the predicted effect c is unchanged.  296 systems with a stored readout, minus the two
with overflowing dumps.  Same folds and learner as scripts/sysimg_clean.py; the readout version is rerun on the same systems.
-> results/sysimg_clean_inc.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
W = os.environ.get("CLEAN_OUT", "/var/tmp/cfrisk/sysimg340_clean"); W2 = W + "_inc"; FAMS = sm.FAMS; SPEC = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}; ids = []
for v in ("ab_inc", "ab_physd"): os.makedirs(f"{W2}/{v}", exist_ok=True)
for f in sorted(os.listdir(f"{W}/rho0")):
    sid = f[:-4]
    if not os.path.exists(f"{W}/ab_clean/{sid}.npz"): continue
    z = dict(np.load(f"{W}/ab_clean/{sid}.npz")); rho = np.load(f"{W}/rho0/{f}") / z["sd_d"]; z["r"] = (z["r"].astype(np.float64) + rho).astype(np.float32)
    for fam in FAMS: z[f"t_{fam}"] = (z[f"t_{fam}"].astype(np.float64) + rho).astype(np.float32)
    np.savez(f"{W2}/ab_inc/{sid}.npz", **z); ids.append(sid)
    if not os.path.lexists(f"{W2}/ab_physd/{sid}.npz"): os.symlink(os.path.realpath(f"{W}/ab_physd/{sid}.npz"), f"{W2}/ab_physd/{sid}.npz")
print(len(ids), "systems", flush=True); OUT = {}
for ver in ("inc", "physd"):
    ns = sm.pop(W2, "data/systems_img.json", "ab_" + ver); ids = sorted(ns["ALL"]); tasks = sorted({SPEC[i]["task"] for i in ids}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}; R = {}
    for k in range(5):
        F = sm.fit_all(ns, [i for i in ids if FOLD[SPEC[i]["task"]] != k])
        for i in ids:
            if FOLD[SPEC[i]["task"]] == k: R[i] = ns["one"](i, F[:5]); R[i]["th"] = [float(x) for x in np.mean([np.linalg.solve(np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]), np.array([d["rt"].sum(), d["ct"].sum()])) for d in ns["ALL"][i]["fam"].values()], 0)]
    OUT[ver] = R; json.dump(OUT, open(f"{ROOT}/results/sysimg_clean_inc.json", "w")); KS = ("oi", "rr", "gconst", "alearn_b1", "a1_blearn", "full", "oracle"); md = lambda I, kk: float(np.median([R[i][kk] for i in I]))
    for name, I in [("all", ids)] + [(f"H={h}", [i for i in ids if SPEC[i]["H"] == h]) for h in (1, 4, 8, 16, 32)] + [(f"beh={b}", [i for i in ids if SPEC[i]["behaviour"] == b]) for b in ("low", "mixed", "high", "rand")]:
        print(f"{ver:6s} {name:9s} n={len(I):3d} " + " ".join(f"{kk} {md(I, kk):+.3f}" for kk in KS) + f" | a* {np.median([R[i]['th'][0] for i in I]):.2f} b* {np.median([R[i]['th'][1] for i in I]):.2f} | prior>reuse {sum(R[i]['full'] > R[i]['rr'] for i in I)} prior>const {sum(R[i]['full'] > R[i]['gconst'] for i in I)} prior>a-only {sum(R[i]['full'] > R[i]['alearn_b1'] for i in I)} diff_rr {np.median([R[i]['full'] - R[i]['rr'] for i in I]):+.3f} diff_const {np.median([R[i]['full'] - R[i]['gconst'] for i in I]):+.3f}", flush=True)
