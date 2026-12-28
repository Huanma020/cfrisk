"""Round-3 figures of the gain-correction paper (style: scripts/figstyle2.py). Data: results/final4_gain.jsonl (frozen
scoring, seeds 50-59), results/gain_describe.json, results/gain_scaling.jsonl, results/gain_xsim.jsonl (dev seeds)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import figstyle2 as fs
from figstyle2 import plt, ROOT, NAME, OURS, OURS_L, G1, G2, G3, INK, INK2, GRID, ORANGE, RED, METHOD
F = [json.loads(l) for l in open(f"{ROOT}/results/final4_gain.jsonl")][-1]["per_task"]; D = json.load(open(f"{ROOT}/results/gain_describe.json"))
TASKS = ["lift", "can", "square", "tool_hang", "pickcube", "pushcube", "stackcube", "pullcube", "pokecube", "liftpeg", "rollball"]
SER = [("goi", "Model prediction", G1), ("gh", "Residual reuse", G2), ("signed", "Best learned baseline", G3), ("method", f"{METHOD} (ours)", OURS)]

def fig_tasks():
    fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.75), gridspec_kw=dict(wspace=0.5, hspace=0.62)); axes = axes.ravel()
    for ax, T in zip(axes, TASKS + ["mean"]):
        if T == "mean": m = [np.mean([np.mean(F[t]["ope_" + k]) for t in TASKS]) for k, _, _ in SER]; se = [0] * 4
        else: m = [np.mean(F[T]["ope_" + k]) for k, _, _ in SER]; se = [np.std(F[T]["ope_" + k], ddof=1) / np.sqrt(len(F[T]["ope_" + k])) for k, _, _ in SER]
        top = max(sorted(m)[-2] * 1.28, m[3] * 2.0, m[1] * 1.28); x = np.arange(4)
        ax.bar(x, np.minimum(m, top), 0.78, color=[c for _, _, c in SER], zorder=3)
        if T != "mean": ax.errorbar(x, np.minimum(m, top), [s if v < top else 0 for s, v in zip(se, m)], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.4, capthick=0.7, zorder=4)
        for xi, v in zip(x, m):
            if v >= top: ax.text(xi, top * 0.97, f"{v:.2f}", ha="center", va="top", fontsize=6.3, color=INK2, rotation=90)
        ax.text(3.05, min(m[3], top) + (se[3] if T != "mean" else 0) + top * 0.035, f"{m[3]:.2f}" if m[3] >= 0.1 else f"{m[3]:.3f}", ha="center", va="bottom", fontsize=6.2, color=OURS, fontweight="bold")
        ax.set_ylim(0, top); ax.set_xticks([]); ax.set_xlim(-0.6, 3.6); ax.locator_params(axis="y", nbins=3); ax.tick_params(axis="y", pad=1.5)
        ax.set_title("Mean of 11 tasks" if T == "mean" else NAME[T], fontsize=8, pad=11 if T != "mean" else 11, fontweight="bold" if T == "mean" else "normal")
        ax.text(0.5, 1.035, "" if T == "mean" else ("RoboMimic" if T in TASKS[:4] else "ManiSkill"), transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=INK2)
        if T == "mean": ax.set_facecolor("#F4F6FA")
    axes[0].set_ylabel("Error of mean gain  (↓)"); axes[6].set_ylabel("Error of mean gain  (↓)")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in SER]; fig.legend(h, [n for _, n, _ in SER], ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.045), columnspacing=2.0, handlelength=1.2, handleheight=0.9, fontsize=7.5)
    fs.save(fig, "fig_tasks")

def fig_analysis():
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.85), gridspec_kw=dict(wspace=0.58, width_ratios=[1, 1, 1.05, 1.25]))
    S = [json.loads(l)["res"] for l in open(f"{ROOT}/results/gain_scaling.jsonl")]; ks = sorted(int(k) for k in S[0] if k != "rr"); rr = np.mean([s["rr"] for s in S])
    M = np.array([[np.mean([r["ope"] for r in s[str(k)]]) for k in ks] for s in S]); mu = M.mean(0); sd = np.array([np.std([np.mean([s[str(k)][j]["ope"] for s in S]) for j in range(len(S[0][str(k)]))]) for k in ks])
    a = ax[0]; a.axhline(rr, color=INK, lw=1.0, ls=(0, (4, 2.5))); a.text(10.6, rr + 0.007, "no correction", ha="right", va="bottom", fontsize=6.8, color=INK)
    a.fill_between(ks, mu - sd, mu + sd, color=OURS, alpha=0.18, lw=0); a.plot(ks, mu, "-o", color=OURS, ms=3.4, mfc="white", mew=1.2, clip_on=False)
    a.set_xticks(ks); a.set_xlabel("Source tasks"); a.set_ylabel("Error of mean gain  (↓)"); a.set_ylim(0.1, 0.38); a.set_xlim(0.4, 10.8); fs.grid(a); fs.letter(a, "a", "More source tasks", x=-0.36, dx=0.13)
    T = D["per_task"]; n = np.array([T[t]["cal"]["n"] for t in T], float); pool = lambda k: (np.array([T[t]["cal"][k] for t in T]) * n).sum(0) / n.sum(0); g, gh, goi, m = pool("g"), pool("gh"), pool("goi"), pool("m")
    b = ax[1]; lim = (-3.4, 3.4); b.plot(lim, lim, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1); b.plot(goi, g, "-", color=ORANGE, lw=1.3, marker="^", ms=2.6, label="Model prediction"); b.plot(gh, g, "-", color=G3, lw=1.3, marker="s", ms=2.4, label="Residual reuse"); b.plot(m, g, "-o", color=OURS, ms=2.8, lw=1.6, label=METHOD)
    b.set_xlim(*lim); b.set_ylim(-2.6, 2.6); b.set_xlabel("Estimated gain"); b.set_ylabel("True gain"); b.set_xticks([-2, 0, 2]); b.set_yticks([-2, 0, 2]); fs.grid(b, "both"); b.legend(loc="upper left", handlelength=0.9, handletextpad=0.3, borderaxespad=0.0, labelspacing=0.2, fontsize=5.8, bbox_to_anchor=(-0.02, 1.02)); fs.letter(b, "b", "Calibration", x=-0.3, dx=0.13)
    FAM = ["support", "local", "uniform", "flip"]; c = ax[2]; w = 0.4
    for k, (key, col, tc) in enumerate([("ope_gh", G2, INK2), ("ope_m", OURS, OURS)]):
        v = [np.mean([T[t]["fam"][f][key] for t in T]) for f in FAM]; x = np.arange(4) + (k - 0.5) * w; c.bar(x, v, w * 0.94, color=col, zorder=3)
        for xi, vi in zip(x, v): c.text(xi, vi + 0.012, f"{vi:.2f}"[1:], ha="center", fontsize=6.0, color=tc)
    c.set_xticks(range(4)); c.set_xticklabels(["Supp.", "Local", "Unif.", "Flip"], fontsize=6.2); c.set_ylim(0, 0.62); c.set_ylabel("Error of mean gain  (↓)"); c.set_xlabel("Alternative action"); fs.grid(c); fs.letter(c, "c", "By action type", x=-0.33, dx=0.13)
    X = [json.loads(l) for l in open(f"{ROOT}/results/gain_xsim.jsonl")][-1]["per_task"]; mm = lambda k: np.mean([X[t][k] for t in X]); d = ax[3]
    rows = [("Other simulator only", mm("xsim"), RED), ("No correction", mm("gh"), G2), ("1% of twin labels", mm("frac0.01"), OURS_L), ("Same simulator only", mm("samesim"), OURS_L), ("All ten tasks", mm("loto"), OURS)]; y = np.arange(len(rows))[::-1]
    d.barh(y, [r[1] for r in rows], 0.72, color=[r[2] for r in rows], zorder=3)
    for yi, (nm, v, col) in zip(y, rows): d.text(v + 0.008, yi, f"{v:.3f}" if v > 0.25 else f"{v:.3f}  {nm}", va="center", fontsize=6.4, color=INK)
    d.set_yticks([]); [d.text(0.006, yi, nm, va="center", ha="left", fontsize=6.4, color="white" if col == RED else INK, zorder=5) for yi, (nm, v, col) in zip(y, rows) if v > 0.25]; d.set_xlim(0, 0.47); d.set_xlabel("Error of mean gain  (↓)"); d.tick_params(axis="y", length=0); fs.grid(d, "x"); fs.letter(d, "d", "Which source tasks", x=-0.08, dx=0.1)
    fs.save(fig, "fig_analysis")
fig_tasks(); fig_analysis(); print("ok")
