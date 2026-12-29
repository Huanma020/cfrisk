"""A91 summary: ART (results/sys_art.jsonl) against TwinPrior and the one-coefficient rows of A90 (results/sys_w1*.jsonl), per
system; medians, wins and a 95% task-clustered bootstrap interval (2000 resamples over tasks) of the median difference."""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]
A = {r["sys"]: r for r in L("results/sys_art.jsonl")}; W = {r["sys"]: r for r in L("results/sys_w1.jsonl")}; M = L("results/sys_w1_ms.jsonl")
def rep(name, rows):
    T = sorted({w["task"] for _, w in rows}); rs = np.random.default_rng(0); ti = {t: [j for j, (_, w) in enumerate(rows) if w["task"] == t] for t in T}
    print(f"== {name}  n={len(rows)}  tasks={len(T)}  ART selection {dict(zip(*np.unique(sum([a['sel'] for a, _ in rows], []), return_counts=True)))}  gamma>0 in {sum(g > 0 for a, _ in rows for g in a['gamma'])}/{2*len(rows)} folds")
    full = np.array([w["full"] for _, w in rows])
    for k, v in [("rr", [a["rr"] for a, _ in rows]), ("ART const", [a["const"] for a, _ in rows]), ("ART gain", [a["gain"] for a, _ in rows]), ("ART full map", [a["full"] for a, _ in rows]), ("ART (selected)", [a["art"] for a, _ in rows]),
                 ("(1,beta(x))", [w["a1_blearn"] for _, w in rows]), ("(alpha(x),1)", [w["alearn_b1"] for _, w in rows]), ("TwinPrior", full)]:
        v = np.array(v); dd = full - v; art = np.array([a["art"] for a, _ in rows]); bt = [np.median(dd[np.concatenate([ti[T[t]] for t in rs.choice(len(T), len(T))])]) for _ in range(2000)]
        print(f"  {k:15s} median {np.median(v):.3f}  above rr {int((v > np.array([a['rr'] for a, _ in rows]) + 1e-9).sum())}  TwinPrior better on {int((dd > 0).sum())}/{len(rows)}  median diff {np.median(dd):+.3f} CI [{np.percentile(bt, 2.5):+.3f},{np.percentile(bt, 97.5):+.3f}]")
rep("Meta-World, unseen tasks (5 folds)", [(A[s], W[s]) for s in sorted(W)])
for st in ("mw->ms", "ms_task"): rep(f"ManiSkill, sources {st}", [(A[w["sys"]], w) for w in M if w["setting"] == st])
