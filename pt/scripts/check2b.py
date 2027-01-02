"""Check 2b (no training): inside one behaviour class and one block length, is a better fit of the logs still associated
with worse action effects?  Per development system (296 with a stored predictor): held-out factual R2 of the logged
transitions (results/sysimg_factual.jsonl) against (i) the correlation between the predicted effect c and the true effect
y_cf - y_obs over queries and coordinates, (ii) the model-alone counterfactual R2, (iii) beta*; readout coordinates
(ab_physd dumps).  Reported: the between-group table, then Spearman correlations inside each (behaviour, H) cell and pooled
after removing cell means.  -> pt/results/check2b.json"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); S = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); FAMS = ("support", "local", "uniform", "flip")
SP = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}; F = {}
for l in open(f"{ROOT}/results/sysimg_factual.jsonl"): r = json.loads(l); F[r["id"]] = r
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spear(x, y): return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1]) if len(x) > 2 else float("nan")
R = {}
for i in sorted(F):
    z = np.load(f"{S}/ab_physd/{i}.npz"); m = z["active"]; r = z["r"][:, m].astype(np.float64); C, T = [], []; num = den = sse = sst = 0.0
    for f in FAMS: c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); C.append(c.ravel()); T.append((t - r).ravel()); num += ((t - r) * c).sum(); den += (c * c).sum(); sse += ((t - c) ** 2).sum(); sst += (t ** 2).sum()
    C, T = np.concatenate(C), np.concatenate(T); R[i] = dict(fact=F[i]["fact_r2"], eff_corr=float(np.corrcoef(C, T)[0, 1]), eff_slope=float(num / den), cf_model=float(1 - sse / sst), eff_r2=float(1 - ((T - C) ** 2).sum() / (T ** 2).sum()), beh=SP[i]["behaviour"], H=SP[i]["H"], dist=SP[i]["disturbance"])
ids = sorted(R); g = lambda k, I=ids: np.array([R[i][k] for i in I]); OUT = dict(groups={}, cells={}, pooled={})
print("by behaviour (median): factual R2 | effect correlation | effect slope (true on predicted) | R2 of the predicted effect | counterfactual model-alone R2")
for b in ("low", "mixed", "high", "rand"):
    I = [i for i in ids if R[i]["beh"] == b]; OUT["groups"][b] = {k: float(np.median(g(k, I))) for k in ("fact", "eff_corr", "eff_slope", "eff_r2", "cf_model")}; print(f"  {b:6s} n={len(I):3d}", " | ".join(f"{OUT['groups'][b][k]:+.3f}" for k in ("fact", "eff_corr", "eff_slope", "eff_r2", "cf_model")))
print("between systems, all 296: Spearman(factual R2, effect corr) %.2f, (factual R2, effect R2) %.2f, (factual R2, cf model R2) %.2f" % (spear(g("fact"), g("eff_corr")), spear(g("fact"), g("eff_r2")), spear(g("fact"), g("cf_model"))))
print("inside cells (behaviour, H): n, Spearman of factual R2 with effect corr / effect R2 / cf model R2")
res = {k: [] for k in ("eff_corr", "eff_r2", "cf_model", "eff_slope")}; fr = []
for b in ("low", "mixed", "high", "rand"):
    for h in (1, 4, 8, 16, 32):
        I = [i for i in ids if R[i]["beh"] == b and R[i]["H"] == h]
        if len(I) < 5: continue
        s = {k: spear(g("fact", I), g(k, I)) for k in res}; OUT["cells"][f"{b}_H{h}"] = dict(n=len(I), **s); print(f"  {b:6s} H={h:2d} n={len(I):2d}  {s['eff_corr']:+.2f} / {s['eff_r2']:+.2f} / {s['cf_model']:+.2f}")
        fr += list(rank(g("fact", I)) / len(I) - 0.5)
        for k in res: res[k] += list(rank(g(k, I)) / len(I) - 0.5)
for k in res:
    c = float(np.corrcoef(fr, res[k])[0, 1]); bs = []; rs = np.random.default_rng(0); n = len(fr); fa, ka = np.array(fr), np.array(res[k])
    for _ in range(2000): j = rs.integers(0, n, n); bs.append(np.corrcoef(fa[j], ka[j])[0, 1])
    OUT["pooled"][k] = dict(corr=c, ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], n=n, negative_cells=int(sum(v[k] < 0 for v in OUT["cells"].values())), cells=len(OUT["cells"])); print(f"pooled within-cell rank correlation of factual R2 with {k:9s}: {c:+.2f} [{OUT['pooled'][k]['ci'][0]:+.2f}, {OUT['pooled'][k]['ci'][1]:+.2f}] (n={n}); negative in {OUT['pooled'][k]['negative_cells']} of {len(OUT['cells'])} cells")
json.dump(dict(summary=OUT, per_sys=R), open(f"{ROOT}/pt/results/check2b.json", "w"), indent=0)
