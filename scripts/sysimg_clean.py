"""A116: is the surprise that carries over mainly readout error?  Development image systems, three outcome definitions:
  physd : logged and twin outcome = readout of the rendered frame (the paper's reporting space)
  phys  : logged outcome = readout of the logged frame, twin outcome = simulator state
  clean : logged and twin outcome = simulator state (no readout error in either outcome; the model still predicts in
          feature space and is read out)
For each: five task folds (tasks permuted with seed 0), same learner and inputs (inputs recomputed from that version's
surprise), rows of scripts/sysimg_main.py.  Also the share of the surprise power that is readout error of the logged frame
and the correlation of the readout errors of the logged and the twin frame.  Two systems whose float16 dumps overflow in
simulator coordinates are left out (338).  usage: python scripts/sysimg_clean.py  -> results/sysimg_clean.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); os.environ["SYSCTX"] = "1"
import sysimg_main as sm
S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); DATA = os.environ.get("SYSDATA", "/var/tmp/cfrisk/sysimg_base/data"); W = os.environ.get("CLEAN_OUT", "/var/tmp/cfrisk/sysimg340_clean"); FAMS = sm.FAMS; SPEC = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}
os.makedirs(f"{W}/ab_clean", exist_ok=True); os.makedirs(f"{W}/ab_phys", exist_ok=True); os.makedirs(f"{W}/ab_physd", exist_ok=True); DEC = {}
for sid in sorted(SPEC):
    p = f"{S}/ab_phys/{sid}.npz"
    if not os.path.exists(p): continue
    z = dict(np.load(p)); zd = np.load(f"{S}/ab_physd/{sid}.npz"); ok = all(np.isfinite(z[k].astype(np.float64)).all() for k in ["r"] + [f"t_{f}" for f in FAMS])
    if not ok: print("left out", sid); continue
    D = np.load(f"{DATA}/{sid}/meta.npz"); inc = (D["nxt"] - D["obs"])[~D["is_test"]]; act = inc.std(0) > 1e-6; s1 = D["nxt"][D["ev"]][:, act]; sd = z["sd_d"]; rho1 = (z["y"] - s1) / sd; r = z["r"].astype(np.float64); rc = r - rho1
    dec = dict(ro_share=float((rho1 ** 2).sum() / (r ** 2).sum()), clean_share=float((rc ** 2).sum() / (r ** 2).sum()), H=SPEC[sid]["H"], beh=SPEC[sid]["behaviour"], cc=[])
    for f in FAMS: rcf = (zd[f"ycf_{f}"] - z[f"ycf_{f}"]) / sd; dec["cc"].append(float((rho1 * rcf).sum() / np.sqrt((rho1 ** 2).sum() * (rcf ** 2).sum())))
    DEC[sid] = dec; zc = dict(z); zc["r"] = rc.astype(np.float32); zc["y"] = s1.astype(z["y"].dtype)
    if not os.path.exists(f"{W}/ab_clean/{sid}.npz"): np.savez(f"{W}/ab_clean/{sid}.npz", **zc)
    for v in ("ab_phys", "ab_physd"):
        if not os.path.lexists(f"{W}/{v}/{sid}.npz"): os.symlink(f"{S}/{v}/{sid}.npz", f"{W}/{v}/{sid}.npz")
print(len(DEC), "systems", flush=True); OUT = dict(dec=DEC, ver={})
for ver in ("clean", "physd", "phys"):
    ns = sm.pop(W, "data/systems_img.json", "ab_" + ver); ids = sorted(i for i in ns["ALL"] if i in DEC); tasks = sorted({SPEC[i]["task"] for i in ids}); perm = np.random.default_rng(0).permutation(len(tasks)); FOLD = {tasks[t]: k % 5 for k, t in enumerate(perm)}; R = {}
    for k in range(5):
        F = sm.fit_all(ns, [i for i in ids if FOLD[SPEC[i]["task"]] != k])
        for i in ids:
            if FOLD[SPEC[i]["task"]] == k: R[i] = ns["one"](i, F[:5])
        print(ver, "fold", k, flush=True)
    OUT["ver"][ver] = R; json.dump(OUT, open(f"{ROOT}/results/sysimg_clean.json", "w"))
    KS = ("oi", "rr", "gconst", "alearn_b1", "a1_blearn", "full", "oracle"); md = lambda I, kk: float(np.median([R[i][kk] for i in I]))
    for name, I in [("all", ids)] + [(f"H={h}", [i for i in ids if SPEC[i]["H"] == h]) for h in (1, 4, 8, 16, 32)]:
        print(f"{ver:6s} {name:5s} n={len(I):3d} " + " ".join(f"{kk} {md(I, kk):+.3f}" for kk in KS) + f" | prior>reuse {sum(R[i]['full'] > R[i]['rr'] for i in I)} prior>const {sum(R[i]['full'] > R[i]['gconst'] for i in I)} diff_rr {np.median([R[i]['full'] - R[i]['rr'] for i in I]):+.3f} diff_const {np.median([R[i]['full'] - R[i]['gconst'] for i in I]):+.3f}", flush=True)
for h in (1, 4, 8, 16, 32): I = [i for i in DEC if DEC[i]["H"] == h]; print(f"H={h}: readout-error share of surprise power {np.median([DEC[i]['ro_share'] for i in I]):.2f}, power of the surprise in simulator coordinates / readout coordinates {np.median([DEC[i]['clean_share'] for i in I]):.2f}, correlation of readout errors logged vs twin frame {np.median([np.mean(DEC[i]['cc']) for i in I]):.2f}")
