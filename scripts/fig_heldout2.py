"""fig_heldout.pdf (round-2 style) from logged results only: results/final.jsonl (seeds 20-29), results/final2.jsonl
(seeds 30-39), per-seed margins of seeds 20-29 from results/paper_figs.jsonl. No twin outcome is read here.
(a) AUROC per task: MetaCFR-S vs oracle-best single score, ensemble contrast and action distance (seeds 20-29).
(b) Margin over the oracle-best single score with 95% CI over seeds for both held-out sets; dots = seeds 20-29."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from figstyle import C, NAME, ROOT, panel, grid, save, plt
TASKS = ["lift", "can", "square", "pullcube", "pokecube", "liftpeg"]
J = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]
f1 = [d for d in J("results/final.jsonl") if d.get("preds") == ["C2", "C3v3"]][-1]["per_task"]
f2 = [d for d in J("results/final2.jsonl") if d.get("preds") == ["C2", "C3v3"]][-1]["per_task"]
seedm = [d for d in J("results/paper_figs.jsonl") if d["exp"] == "paper_figs"][-1]["res"]["heldout"]["margins"]
tq = stats.t.ppf(0.975, 9)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.25), sharey=True, gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.08})
y = np.arange(len(TASKS))
for i, T in enumerate(TASKS):
    A = f1[T]["auroc"]; m, b = A["meta"], A[f1[T]["best"]]
    a1.plot([A["act_dist"], m], [i, i], color=C["grid"], lw=1.0, zorder=1)
    a1.plot([b, m], [i, i], color=C["meta_fill"], lw=3.2, solid_capstyle="butt", zorder=2)
    a1.scatter(A["act_dist"], i, s=20, marker="s", facecolor=C["act_fill"], edgecolor=C["act"], lw=0.8, zorder=3)
    a1.scatter(A["ens_contrast"], i, s=22, marker="^", facecolor=C["ens_fill"], edgecolor=C["ens"], lw=0.8, zorder=3)
    a1.scatter(b, i, s=26, marker="o", facecolor="white", edgecolor=C["ink2"], lw=0.9, zorder=4)
    a1.scatter(m, i, s=30, marker="o", facecolor=C["meta"], edgecolor=C["ink"], lw=0.6, zorder=5)
    a1.text(m + 0.008, i, f"+{m - b:.3f}", fontsize=7, va="center", color=C["meta"], weight="bold")
a1.set_yticks(y, [NAME[T] for T in TASKS]); a1.set_ylim(len(TASKS) - 0.5, -0.95); a1.set_xlim(0.62, 0.96); grid(a1, "x")
a1.set_xlabel("AUROC, top-20% errors"); a1.tick_params(axis="y", length=0)
for lab in a1.get_yticklabels(): lab.set_fontweight("bold")
h = [a1.scatter([], [], s=20, marker="s", facecolor=C["act_fill"], edgecolor=C["act"], lw=0.8),
     a1.scatter([], [], s=22, marker="^", facecolor=C["ens_fill"], edgecolor=C["ens"], lw=0.8),
     a1.scatter([], [], s=26, marker="o", facecolor="white", edgecolor=C["ink2"], lw=0.9),
     a1.scatter([], [], s=30, marker="o", facecolor=C["meta"], edgecolor=C["ink"], lw=0.6)]
fig.legend(h, ["Action distance", "Ensemble contrast", "Best single score (hindsight)", "MetaCFR-S (ours)"], loc="lower center",
           bbox_to_anchor=(0.5, 0.985), ncol=4, handletextpad=0.1, columnspacing=1.0, prop={"weight": "bold", "size": 7.2})
panel(a1, "a", "Held-out seeds 20–29")
rng = np.random.RandomState(0); dy = 0.19
a2.axvspan(0.03, 0.08, color=C["meta_fill"], alpha=0.16, lw=0, zorder=0)
a2.axvline(0, color=C["ink"], lw=0.8); a2.axvline(0.03, color=C["ink2"], lw=0.8, ls=(0, (3, 2)))
a2.text(0.0312, -0.68, "pre-registered margin 0.03", fontsize=6.8, color=C["ink2"], ha="left", va="center", style="italic")
for i, T in enumerate(TASKS):
    d = np.array(seedm[T]); a2.scatter(d, i - dy + rng.uniform(-0.09, 0.09, len(d)), s=7, color=C["meta_fill"], edgecolor=C["meta"], lw=0.4, zorder=3)
    for f, off, mk, fc in [(f1, -dy, "o", C["meta"]), (f2, dy, "D", C["gold"])]:
        m = f[T]["margin"]; ci = tq * abs(m / f[T]["t_vs_best"])
        a2.errorbar(m, i + off, xerr=ci, fmt=mk, ms=4.2, mfc=fc, mec=C["ink"], mew=0.6, ecolor=C["ink"], elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=5)
a2.set_xlim(-0.003, 0.072); a2.set_xticks([0, 0.02, 0.04, 0.06]); a2.set_xlabel("Margin over best single score"); grid(a2, "x"); a2.tick_params(axis="y", length=0)
h2 = [a2.errorbar([], [], xerr=[], fmt="o", ms=4.2, mfc=C["meta"], mec=C["ink"], mew=0.6, ecolor=C["ink"], elinewidth=0.9, capsize=1.8),
      a2.errorbar([], [], xerr=[], fmt="D", ms=4.2, mfc=C["gold"], mec=C["ink"], mew=0.6, ecolor=C["ink"], elinewidth=0.9, capsize=1.8)]
a2.legend(h2, ["Seeds 20–29", "Seeds 30–39"], loc="center right", bbox_to_anchor=(1.0, 0.56), prop={"weight": "bold", "size": 7}, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
panel(a2, "b", "Margin, mean ± 95% CI over seeds")
save(fig, "fig_heldout")
print("ok", {T: (round(f1[T]["margin"], 3), round(f2[T]["margin"], 3)) for T in TASKS})
