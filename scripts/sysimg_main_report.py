"""A93: tables from results/sysimg_main.jsonl (last line per version). Median pooled R2 over systems; differences with
task-clustered bootstrap intervals (2000 resamples of tasks). -> reports/sysimg_main_tables.md"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); V = {}
for l in open(os.path.join(ROOT, os.environ.get("IN", "results/sysimg_main.jsonl"))):
    d = json.loads(l); V[d["version"]] = d["systems"]
NAME = dict(physd="CWM predictor, readout coordinates (twin frame through the readout)", feat="CWM predictor, DINOv2 feature space", phys="CWM predictor, readout coordinates, simulator-state target", state="MLP ensemble on simulator state, same episodes and queries")
ROWS = [("oi", "model prediction (0,1)"), ("rr", "residual reuse (1,1)"), ("a1_b0", "(1,0)"), ("a1_b025", "(1,0.25)"), ("a1_b05", "(1,0.5)"), ("a1_blearn", "(1,beta(x)) beta only"), ("alearn_b1", "(alpha(x),1) alpha only"), ("gconst", "two source constants"), ("full", "TwinPrior"), ("a1_boracle", "alpha=1, best beta (target twins)"), ("oracle", "best constants (target twins)")]
out = []; P = lambda s="": out.append(s)
def ci(S, d, rs=np.random.default_rng(0)):
    T = sorted({s["task"] for s in S}); ix = {t: [j for j, s in enumerate(S) if s["task"] == t] for t in T}; bt = [np.median(d[np.concatenate([ix[T[t]] for t in rs.choice(len(T), len(T))])]) for _ in range(2000)]
    return f"{np.median(d):+.3f} [{np.percentile(bt, 2.5):+.3f}, {np.percentile(bt, 97.5):+.3f}]"
for ver in ("physd", "feat", "phys", "state"):
    if ver not in V: continue
    S = V[ver]; n = len(S); P(f"## {NAME[ver]} (n = {n})\n")
    for part, title in (("tasks", "Unseen tasks (five folds inside the image population)"), ("transfer", "Transfer: all models fitted on the 240 MLP state systems of the main text")):
        g = lambda k: np.array([s[part][k] for s in S]); full = g("full"); P(f"**{title}**\n"); P("| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |"); P("|---|---|---|---|")
        for k, nm in ROWS: P(f"| {nm} | {np.median(g(k)):.3f} | {int((full > g(k)).sum())}/{n} | {ci(S, full - g(k)) if k != 'full' else ''} |")
        if any("art" in s for s in S) and part == "tasks":
            A = [s for s in S if "art" in s]; fa = np.array([s[part]["full"] for s in A]); a = np.array([s["art"]["art"] for s in A]); b3 = np.array([max(s["art"][c] for c in ("const", "gain", "full")) for s in A]); ra = np.array([s[part]["rr"] for s in A])
            P(f"| ART (selected) | {np.median(a):.3f} | {int((fa > a).sum())}/{len(A)} | {ci(A, fa - a)} |"); P(f"| ART (best of its three per system) | {np.median(b3):.3f} | {int((fa > b3).sum())}/{len(A)} | {ci(A, fa - b3)} |"); P(f"\nART above residual reuse on {int((a > ra).sum())}/{len(A)}.")
        P(f"\ncontrol alpha = 0 (beta learned): {np.median(g('ctrl_a0')):.3f}, TwinPrior above on {int((full > g('ctrl_a0')).sum())}/{n}.")
        P("target twins (held-out queries): prior alone " + f"{np.median(g('k0')):.3f}; " + "; ".join(f"k={k}: twins {np.median(g(f'target{k}')):.3f}, prior+twins {np.median(g(f'prior+{k}')):.3f} (above twins on {int((g(f'prior+{k}') > g(f'target{k}')).sum())}/{n})" for k in (10, 30, 100)) + "\n")
    P("**Leave one value out**\n"); P("| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |"); P("|---|---|---|---|---|---|---|---|---|")
    for ax in ("behaviour", "H", "disturbance", "strength"):
        for val in sorted({s[ax] for s in S}, key=str):
            T = [s for s in S if s[ax] == val]; g = lambda k: np.array([s[f"lovo_{ax}"][k] for s in T])
            P(f"| {ax} = {val} | {len(T)} | {np.median(g('rr')):.3f} | {np.median(g('gconst')):.3f} | {np.median(g('full')):.3f} | {np.median(g('oracle')):.3f} | {int((g('full') > g('rr')).sum())} | {int((g('full') > g('gconst')).sum())} | {ci(T, g('full') - g('rr'))} |")
    P()
open(os.path.join(ROOT, os.environ.get("REP", "reports/sysimg_main_tables.md")), "w").write("\n".join(out)); print("\n".join(out))
