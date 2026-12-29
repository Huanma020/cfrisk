"""W4: task-clustered 95% bootstrap intervals for Table tab:gain (results/sys_gain3.jsonl: 16 axis splits = first block, 5 task folds = second block).
Per system evaluation (scores averaged over families as in sys_gain3.py): RMSE/s difference (method - rr), ratio of mean-gain
errors (method / rr), selection share difference (method - rr), with and without keeping a. Resampling unit: task (50), all
evaluations of the drawn tasks kept (a system appears in several splits). -> reports/tab_gain_ci.txt"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FAMS = ["support", "local", "uniform", "flip"]
TM = {x["id"]: x["task"] for x in json.load(open(os.path.join(ROOT, "data/systems_stage1.json")))}
R = {}
for l in open(os.path.join(ROOT, "results/sys_gain3.jsonl")):
    r = json.loads(l); R[r["split"]] = r["res"]["per_sys"]          # a rerun of a split replaces the earlier line
def rows(splits):
    out = []
    for sp in splits:
        for sid, e in R[sp].items():
            m = lambda key, k: float(np.nanmean([e[f][key + k] for f in FAMS])); s = e["sel"]
            out.append(dict(task=TM[sid], **{f"{q}_{k}": v for k in ("rr", "abr", "gh") for q, v in (("rm", m("rm_", k)), ("ope", m("ope_", k)), ("cap", s[k] / (s["oracle"] + 1e-12)), ("caps", s[k + "_stay"] / (s["oracle_stay"] + 1e-12)))}))
    return out
def ci(v, tasks, nb=2000):
    v = np.array(v); T = sorted(set(tasks)); ix = {t: np.array([j for j, x in enumerate(tasks) if x == t]) for t in T}; rs = np.random.default_rng(0)
    b = [np.median(v[np.concatenate([ix[T[k]] for k in rs.choice(len(T), len(T))])]) for _ in range(nb)]; return np.median(v), np.percentile(b, 2.5), np.percentile(b, 97.5)
lines = []
for name, sp in (("all axes (16 splits, as the first block of tab:gain)", sorted(s for s in R if not s.startswith("taskfold"))), ("unseen tasks (5 folds)", [s for s in R if s.startswith("taskfold")])):
    Q = rows(sp); tk = [q["task"] for q in Q]; lines.append(f"== {name}: {len(Q)} system evaluations, {len(set(tk))} task clusters")
    for k in ("abr", "gh"):
        for lab, v in (("RMSE/s diff", [q[f"rm_{k}"] - q["rm_rr"] for q in Q]), ("mean-gain error ratio", [q[f"ope_{k}"] / (q["ope_rr"] + 1e-12) for q in Q]), ("selection diff", [q[f"cap_{k}"] - q["cap_rr"] for q in Q]), ("select-or-keep diff", [q[f"caps_{k}"] - q["caps_rr"] for q in Q])):
            m, lo, hi = ci(v, tk); lines.append(f"  {k:3s} vs rr  {lab:22s} median {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
print("\n".join(lines)); open(os.path.join(ROOT, "reports/tab_gain_ci.txt"), "w").write("\n".join(lines) + "\n")
