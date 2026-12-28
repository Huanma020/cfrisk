"""PROTOCOL_MW.md: the unchanged corrector, trained once on the 25 MW-dev tasks, applied once to the 25 MW-held-out tasks."""
import json, os, sys
import numpy as np
from scipy import stats
sys.argv = [sys.argv[0], "xfam"]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "scripts/gain_mw.py")).read().split("mode = sys.argv[1]")[0].replace("assert not T.startswith(\"mw_\") or T in MW", "pass"); exec(src)
HELD = json.load(open(os.path.join(ROOT, "data/mw_split.json")))["heldout"]
TR = [d for T in MW for s in range(5) for d in load(T, s)]; m = fit(TR); ms = fit(TR, slice(0, 3)); m11 = fit([d for T in ELEVEN for s in range(10) for d in load(T, s)]); out = {}
def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
for T in HELD:
    te = [d for s in range(5) for d in load(T, s)]; est = {"gh": [d["gh"] for d in te], "goi": [d["goi"] for d in te], "avg": [(d["gh"] + d["goi"]) / 2 for d in te],
        "signed": [ms.predict(d["X"][:, :3]) * d["sc"] for d in te], "method": [m.predict(d["X"]) * d["sc"] for d in te], "zero11": [m11.predict(d["X"]) * d["sc"] for d in te]}
    o = {}
    for k, e in est.items():
        err = np.array([abs(x.mean() - d["g"].mean()) for x, d in zip(e, te)]).reshape(5, 4); o[k] = float(err.mean()); o[k + "_seeds"] = err.mean(1).tolist(); o[k + "_fam"] = dict(zip(FAMS, err.mean(0).tolist()))
        o[k + "_rmse"] = float(np.mean([np.sqrt(np.mean((x - d["g"]) ** 2)) / d["sc"] for x, d in zip(e, te)]))
    for b in ["gh", "signed"]: o["p_vs_" + b] = float(stats.ttest_rel(o["method_seeds"], o[b + "_seeds"])[1])
    out[T] = o; print(f"{T:30s} " + "  ".join(f"{k} {o[k]:.3f}" for k in est) + f"  rmse {o['gh_rmse']:.3f}>{o['method_rmse']:.3f}", flush=True)
K = ["gh", "goi", "avg", "signed", "method", "zero11"]; M = {k: float(np.mean([out[T][k] for T in HELD])) for k in K}; n = lambda b: int(sum(out[T]["method"] < out[T][b] for T in HELD))
med = float(np.median([out[T]["method"] / out[T]["gh"] for T in HELD])); nr = int(sum(out[T]["method_rmse"] < out[T]["gh_rmse"] for T in HELD))
C = {"H1": M["method"] <= 0.75 * M["gh"] and n("gh") >= 17, "H2": M["method"] <= 0.85 * M["signed"] and n("signed") >= 13, "H3": M["method"] <= 0.75 * M["goi"] and M["method"] <= 0.75 * M["avg"] and n("goi") >= 17, "H4": nr >= 20, "H5": med <= 0.75}
for b in ["gh", "signed"]:
    adj = holm(np.array([out[T]["p_vs_" + b] for T in HELD])); lo = sum(a < 0.05 and out[T]["method"] < out[T][b] for a, T in zip(adj, HELD)); hi = sum(a < 0.05 and out[T]["method"] > out[T][b] for a, T in zip(adj, HELD)); M[f"holm_lower_vs_{b}"] = int(lo); M[f"holm_higher_vs_{b}"] = int(hi)
M.update(lower_vs_gh=n("gh"), lower_vs_goi=n("goi"), lower_vs_avg=n("avg"), lower_vs_signed=n("signed"), zero11_lower_vs_gh=int(sum(out[T]["zero11"] < out[T]["gh"] for T in HELD)), median_ratio=med, rmse_lower=nr,
         rmse_gh=float(np.mean([out[T]["gh_rmse"] for T in HELD])), rmse_method=float(np.mean([out[T]["method_rmse"] for T in HELD])), fam_gh={f: float(np.mean([out[T]["gh_fam"][f] for T in HELD])) for f in FAMS}, fam_method={f: float(np.mean([out[T]["method_fam"][f] for T in HELD])) for f in FAMS})
print(json.dumps(M)); print("CRITERIA", C)
open(os.path.join(ROOT, "results/mw_heldout.jsonl"), "a").write(json.dumps(dict(exp="mw_heldout", summary=M, criteria={k: bool(v) for k, v in C.items()}, per_task=out)) + "\n")
