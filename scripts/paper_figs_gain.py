"""Figures of the gain-correction main line. Data: results/final4_gain.jsonl (frozen scoring, seeds 50-59),
results/gain_describe.json (descriptive breakdown of the same predictions), results/gain_scaling.jsonl (dev seeds)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import figstyle as fs
from figstyle import C, plt, NAME, ROOT
F = [json.loads(l) for l in open(f"{ROOT}/results/final4_gain.jsonl")][-1]["per_task"]; Dsc = json.load(open(f"{ROOT}/results/gain_describe.json"))
TASKS = ["can", "lift", "square", "tool_hang", "liftpeg", "pokecube", "pullcube", "pickcube", "pushcube", "stackcube", "rollball"]
SER = [("gh", "Residual reuse", C["neutral"], C["neutral_fill"]), ("goi", "Model prediction", C["ens"], C["ens_fill"]), ("signed", "Strongest simple baseline", C["act"], C["act_fill"]), ("method", "Cross-task corrector (ours)", C["meta"], C["meta_fill"])]

def fig_main():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[3.25, 1], wspace=0.42)); w = 0.2; YM = 0.72
    for k, (key, lab, ce, cf) in enumerate(SER):
        m = np.array([np.mean(F[T]["ope_" + key]) for T in TASKS]); se = np.array([np.std(F[T]["ope_" + key], ddof=1) / np.sqrt(len(F[T]["ope_" + key])) for T in TASKS]); x = np.arange(len(TASKS)) + (k - 1.5) * w
        ax.bar(x, np.minimum(m, YM), w * 0.9, color=cf, edgecolor=ce, lw=0.9, label=lab, zorder=3); ok = m < YM
        ax.errorbar(x[ok], m[ok], se[ok], fmt="none", ecolor=C["ink"], elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=4)
        for xi, mi in zip(x[~ok], m[~ok]): ax.text(xi, YM + 0.006, f"{mi:.2f}", ha="center", va="bottom", fontsize=6.5, color=ce, fontweight="bold", clip_on=False)
    ax.axvline(3.5, color=C["ink2"], lw=0.6, ls=(0, (3, 2))); ax.text(1.2, YM * 0.985, "RoboMimic", ha="center", va="top", fontsize=7.5, style="italic", color=C["ink2"]); ax.text(7.0, YM * 0.985, "ManiSkill", ha="center", va="top", fontsize=7.5, style="italic", color=C["ink2"])
    ax.set_xticks(range(len(TASKS))); ax.set_xticklabels([NAME[T] for T in TASKS], rotation=28, ha="right", rotation_mode="anchor", fontweight="bold"); ax.set_ylim(0, YM); ax.set_xlim(-0.6, len(TASKS) - 0.4)
    ax.set_ylabel("Error of the mean gain"); fs.grid(ax); ax.set_title("(a) Held-out seeds, each task left out of training", loc="left", pad=11)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.27), columnspacing=1.2, handlelength=1.3, handletextpad=0.5, prop=dict(weight="bold", size=7))
    ALL = [("goi", "Model prediction", 1), ("avg", "Average of the two", 0), ("lin", "Linear map", 0), ("gh", "Residual reuse", 0), ("base", "Trees, base features", 2), ("signed", "Trees, two estimates", 2), ("mlp", "MLP, our inputs", 3), ("method", "Corrector (ours)", 3)]
    col = {0: (C["neutral"], C["neutral_fill"]), 1: (C["ens"], C["ens_fill"]), 2: (C["act"], C["act_fill"]), 3: (C["meta"], C["meta_fill"])}
    v = [np.mean([np.mean(F[T]["ope_" + k]) for T in F]) for k, _, _ in ALL]; y = np.arange(len(ALL))[::-1]
    bx.barh(y, v, 0.68, color=[col[c][1] for _, _, c in ALL], edgecolor=[col[c][0] for _, _, c in ALL], lw=0.9, zorder=3)
    for yi, vi in zip(y, v): bx.text(vi + 0.008, yi, f"{vi:.3f}", va="center", fontsize=6.8, fontweight="bold")
    bx.set_yticks(y); bx.set_yticklabels([n for _, n, _ in ALL], fontweight="bold"); bx.set_xlim(0, 0.46); bx.set_xlabel("Mean over 11 tasks"); fs.grid(bx, "x"); bx.set_title("(b) All estimators", loc="left", x=-0.75, pad=11)
    fs.save(fig, "fig_gain_main")

def fig_analysis():
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.12]))
    S = [json.loads(l)["res"] for l in open(f"{ROOT}/results/gain_scaling.jsonl")]; ks = sorted(int(k) for k in S[0] if k != "rr"); rr = np.mean([s["rr"] for s in S])
    M = np.array([[np.mean([r["ope"] for r in s[str(k)]]) for k in ks] for s in S]); mu = M.mean(0); sd = np.array([np.std([np.mean([s[str(k)][j]["ope"] for s in S]) for j in range(len(S[0][str(k)]))]) for k in ks])
    a = ax[0]; a.axhline(rr, color=C["neutral"], lw=1.2, ls=(0, (4, 2))); a.text(10, rr + 0.006, "residual reuse", ha="right", va="bottom", fontsize=7, color=C["ink2"], fontweight="bold")
    a.fill_between(ks, mu - sd, mu + sd, color=C["meta_fill"], alpha=0.55, lw=0); a.plot(ks, mu, "-o", color=C["meta"], ms=3.6, mfc="white", mew=1.1)
    frac = [int(np.sum(M[:, i] < np.array([s["rr"] for s in S]))) for i in range(len(ks))]
    for k, m_, f in zip(ks, mu, frac): a.annotate(f"{f}/11", (k, m_), textcoords="offset points", xytext=((11, 3) if k <= 2 else (0, -10)), ha="center", fontsize=6.5, color=C["meta"], fontweight="bold")
    a.set_xticks(ks); a.set_xlabel("Number of source tasks"); a.set_ylabel("Error of the mean gain"); a.set_ylim(0.1, 0.38); a.set_xlim(0.5, 10.9); fs.grid(a); fs.panel(a, "a", "More source tasks help", x=-0.22)
    # (b) calibration, pooled over tasks, weights = counts
    T = Dsc["per_task"]; n = np.array([T[t]["cal"]["n"] for t in T], float); pool = lambda k: (np.array([T[t]["cal"][k] for t in T]) * n).sum(0) / n.sum(0)
    g, gh, goi, m = pool("g"), pool("gh"), pool("goi"), pool("m"); b = ax[1]; lim = (-4.2, 4.2); b.plot(lim, lim, color=C["ink2"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    b.plot(gh, g, "-s", color=C["neutral"], ms=2.8, lw=1.1, label="Residual reuse"); b.plot(goi, g, "-^", color=C["ens"], ms=2.8, lw=1.1, label="Model prediction"); b.plot(m, g, "-o", color=C["meta"], ms=3.0, lw=1.3, label="Corrector")
    b.set_xlim(*lim); b.set_ylim(-2.6, 2.6); b.set_xlabel(r"Estimated gain / $s$ (bin mean)"); b.set_ylabel(r"True gain / $s$"); fs.grid(b, "both"); b.legend(loc="upper left", handlelength=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3, prop=dict(weight="bold", size=6.2)); fs.panel(b, "b", "Calibration (held-out)", x=-0.22)
    # (c) by query family
    FAM = ["support", "local", "uniform", "flip"]; c = ax[2]; w = 0.42
    for k, (key, lab, ce, cf) in enumerate([("ope_gh", "Residual reuse", C["neutral"], C["neutral_fill"]), ("ope_m", "Corrector", C["meta"], C["meta_fill"])]):
        v = [np.mean([T[t]["fam"][f][key] for t in T]) for f in FAM]; x = np.arange(4) + (k - 0.5) * w; c.bar(x, v, w * 0.92, color=cf, edgecolor=ce, lw=0.9, label=lab, zorder=3)
        for xi, vi in zip(x, v): c.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=6.2, fontweight="bold", color=ce)
    c.set_xticks(range(4)); c.set_xticklabels([f.capitalize() for f in FAM], fontweight="bold"); c.set_ylabel("Error of the mean gain"); c.set_ylim(0, 0.78); fs.grid(c); c.legend(loc="upper left", handlelength=1.2, prop=dict(weight="bold", size=6.8)); fs.panel(c, "c", "By kind of alternative action", x=-0.2)
    fs.save(fig, "fig_gain_analysis")
fig_main(); fig_analysis(); print("ok")
