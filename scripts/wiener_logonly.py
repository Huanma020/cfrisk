"""A117: log-only rules built from the readout error of the logged frame (reviewers, round 1).  Development image systems,
readout coordinates (ab_physd).  The logs contain the simulator state of the logged next frame (the readout is fitted on it), so
rho = readout(logged next frame) - logged state is a factual quantity.  Rules, all without twins:
  wiener   : alpha = clip(1 - |rho|^2 / |r|^2, 0, 1) per system, beta = 1
  state    : surprise taken against the logged state instead of its readout, r_s = r - rho, alpha = beta = 1
  state_w  : r_s with alpha = clip(1 - |rho|^2/|r|^2 ...) not defined; instead alpha_s = <r_s, r>/|r_s|^2 clipped to [0,1] (projection of
             the readout surprise on the state surprise), beta = 1
R2 pooled over the four query families as in scripts/sysimg_main.py; compared with the rows of results/sysimg_clean.json (physd).
usage: python scripts/wiener_logonly.py -> results/wiener_logonly.json"""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = "/var/tmp/cfrisk/sysimg340"; DATA = "/var/tmp/cfrisk/sysimg_base/data"; FAMS = ("support", "local", "uniform", "flip")
C = json.load(open(f"{ROOT}/results/sysimg_clean.json"))["ver"]["physd"]; OUT = {}
for sid in sorted(C):
    z = np.load(f"{S}/ab_physd/{sid}.npz"); D = np.load(f"{DATA}/{sid}/meta.npz"); inc = (D["nxt"] - D["obs"])[~D["is_test"]]; act = inc.std(0) > 1e-6
    rho = (z["y"].astype(np.float64) - D["nxt"][D["ev"]][:, act]) / z["sd_d"]; r = z["r"].astype(np.float64); rs = r - rho
    aw = float(np.clip(1 - (rho ** 2).sum() / (r ** 2).sum(), 0, 1)); as_ = float(np.clip((rs * r).sum() / (rs ** 2).sum(), 0, 1)); sse = dict(rr=0.0, wiener=0.0, state=0.0, state_w=0.0); sst = 0.0
    for f in FAMS:
        t = z[f"t_{f}"].astype(np.float64); c = z[f"c_{f}"].astype(np.float64); sst += (t ** 2).sum()
        for k, p in (("rr", r + c), ("wiener", aw * r + c), ("state", rs + c), ("state_w", as_ * rs + c)): sse[k] += ((t - p) ** 2).sum()
    OUT[sid] = dict({k: 1 - v / sst for k, v in sse.items()}, aw=aw, as_=as_, share=float((rho ** 2).sum() / (r ** 2).sum()))
json.dump(OUT, open(f"{ROOT}/results/wiener_logonly.json", "w")); I = sorted(OUT); md = lambda f: float(np.median([f(i) for i in I]))
print(len(I), "systems; check reuse: mine", round(md(lambda i: OUT[i]["rr"]), 3), "shared code", round(md(lambda i: C[i]["rr"]), 3), "max abs diff", max(abs(OUT[i]["rr"] - C[i]["rr"]) for i in I))
print("readout-error share of surprise power, median", round(md(lambda i: OUT[i]["share"]), 2), "; wiener alpha median", round(md(lambda i: OUT[i]["aw"]), 2), "; systems with alpha 0:", sum(OUT[i]["aw"] == 0 for i in I))
for k in ("wiener", "state", "state_w"):
    print(f"{k:8s} median {md(lambda i: OUT[i][k]):.3f} above reuse {sum(OUT[i][k] > C[i]['rr'] for i in I)} ; prior above it {sum(C[i]['full'] > OUT[i][k] for i in I)} (median diff {md(lambda i: C[i]['full'] - OUT[i][k]):+.3f}); constants above it {sum(C[i]['gconst'] > OUT[i][k] for i in I)}")
print("reference medians: reuse", round(md(lambda i: C[i]["rr"]), 3), "constants", round(md(lambda i: C[i]["gconst"]), 3), "prior", round(md(lambda i: C[i]["full"]), 3), "best", round(md(lambda i: C[i]["oracle"]), 3))
