"""Summary of pt/results/check2a.jsonl: counts of near-state, different-action pairs and the per-system correlation of each
log-only effect estimate with the exact twins' effect, against the model's predicted effect."""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = [json.loads(l) for l in open(f"{ROOT}/pt/results/check2a.jsonl")]; md = lambda x: float(np.median(x))
EST = ["model", "glin"] + [f"{e}_{m}{k}" for m in ("feat", "oracle") for e in ("pair", "pair2", "loclin") for k in (10, 50, 200)]
print("counts (median over systems): share of logged transitions with a near state in another episode | with a near state whose action differs by > 0.3 sd | median number of such partners | action distance to near states / to any state")
for b in ("low", "mixed", "high", "rand"):
    I = [r for r in R if r["beh"] == b]; c = lambda k: md([r["counts"][k] for r in I]); print(f"  {b:6s} n={len(I):3d}  {c('near_share'):.2f} | {c('pair_share'):.2f} | {c('pair_median'):.0f} | {c('near_adist'):.2f} / {c('any_adist'):.2f}")
def table(sel, key, title):
    print(title); print("  %-16s" % "estimate" + "".join(f"{b:>22s}" for b in ("low", "mixed", "high", "rand")))
    for e in EST:
        row = "  %-16s" % e
        for b in ("low", "mixed", "high", "rand"):
            I = [r for r in R if r["beh"] == b and sel(r)]; v = np.array([key(r)[e][0] for r in I]); m = np.array([key(r)["model"][0] for r in I]); row += f"   {md(v):+.3f} ({int((v > m).sum()):3d}/{len(I):3d})"
        print(row)
table(lambda r: True, lambda r: r["all"], "correlation with the true effect, four families pooled: median (systems above the model)")
for f in ("support", "local", "uniform", "flip"): table(lambda r: True, lambda r, f=f: r["fam"][f], f"family {f}")
for h in (1, 4, 8, 16, 32): table(lambda r, h=h: r["H"] == h, lambda r: r["all"], f"block length H={h}, pooled families")
print("effect R2 (1 - SSE / sum true^2), pooled families, median: " + "; ".join(f"{b}: model {md([r['all']['model'][1] for r in R if r['beh'] == b]):+.3f} pair {md([r['all']['pair_feat50'][1] for r in R if r['beh'] == b]):+.3f} loclin {md([r['all']['loclin_feat50'][1] for r in R if r['beh'] == b]):+.3f}" for b in ("low", "mixed", "high", "rand")))
low = [r for r in R if r["beh"] == "low"]; ok = {}
for e in ("pair_feat50", "loclin_feat50"):
    v = np.array([r["all"][e][0] for r in low]); m = np.array([r["all"]["model"][0] for r in low]); ok[e] = bool(md(v) > md(m) and (v > m).sum() > len(low) / 2); print(f"decision rule, {e}: median {md(v):+.3f} vs model {md(m):+.3f}; above on {int((v > m).sum())}/{len(low)} -> {'pass' if ok[e] else 'fail'}")
print("2a:", "PASS" if any(ok.values()) else "FAIL")
