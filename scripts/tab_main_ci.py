"""W4: task-clustered 95% bootstrap intervals (2000 resamples over tasks) of the median per-system difference
TwinPrior - residual reuse for each column of Table tab:main. -> reports/tab_main_ci.txt"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]
TM = {x["id"]: x["task"] for x in json.load(open(os.path.join(ROOT, "data/systems_stage1.json")))}; TS = {x["id"]: x["task"] for x in json.load(open(os.path.join(ROOT, "data/systems_ms.json")))}
def ci(d, tasks, nb=2000):
    d = np.array(d); T = sorted(set(tasks)); ix = {t: [j for j, x in enumerate(tasks) if x == t] for t in T}; rs = np.random.default_rng(0)
    b = [np.median(d[np.concatenate([ix[T[k]] for k in rs.choice(len(T), len(T))])]) for _ in range(nb)]
    return float(np.median(d)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(T)
cols = {}
W = L("results/sys_w1.jsonl"); cols["MW <- other MW tasks"] = ci([r["full"] - r["rr"] for r in W], [r["task"] for r in W])
X = list({r["sys"]: r for r in L("results/sys_xeng.jsonl") if r.get("setting") == "ms->mw"}.values()); cols["MW <- ManiSkill"] = ci([r["r2_prior"] - r["r2_rr"] for r in X], [TM[r["sys"]] for r in X])
M = L("results/sys_w1_ms.jsonl")
for st, nm in (("mw->ms", "MS <- Meta-World"), ("both->ms_task", "MS <- both"), ("ms_task", "MS <- other MS tasks")):
    Q = [r for r in M if r["setting"] == st]; cols[nm] = ci([r["full"] - r["rr"] for r in Q], [r["task"] for r in Q])
out = "\n".join(f"{k:24s} median diff {v[0]:+.3f}  95% CI [{v[1]:+.3f}, {v[2]:+.3f}]  ({v[3]} task clusters)" for k, v in cols.items())
print(out); open(os.path.join(ROOT, "reports/tab_main_ci.txt"), "w").write(out + "\n")
