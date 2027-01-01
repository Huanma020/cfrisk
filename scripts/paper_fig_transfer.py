"""Figure fig_transfer_cwm: every test of the image-trained TwinPrior on systems it was not developed on, in one view
(readout coordinates). Rows: unseen tasks (development, 340), sealed series (120) and its new-values half (60), other
encoders (DINOv2-B, MAE, SigLIP 2; 3 x 60), other predictor recipes (4 x 24), ManiSkill (84). (a) medians of residual reuse, source constants, TwinPrior and
best constants; (b) median improvement over residual reuse with task-clustered 95% intervals and the count of systems above it.
Reads results/sysimg_coef_physd340c.json, img_score.jsonl, pop_transfer.jsonl, msimg_eval.jsonl."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle2 import *
from matplotlib.lines import Line2D
METHOD = "TwinPrior"; rd = lambda n: [json.loads(l) for l in open(f"{ROOT}/results/{n}")]; ROWS = []
def add(name, sub, P, tasks):      # P: list of dicts with rr, gconst, full, oracle
    v = {k: np.array([p[k] for p in P]) for k in ("rr", "gconst", "full", "oracle")}; d = v["full"] - v["rr"]; tk = sorted(set(tasks)); ix = {t: [j for j, x in enumerate(tasks) if x == t] for t in tk}; rs = np.random.default_rng(0)
    b = [np.median(d[np.concatenate([ix[tk[k]] for k in rs.choice(len(tk), len(tk))])]) for _ in range(2000)]
    ROWS.append(dict(name=name, sub=sub, n=len(P), med={k: float(np.median(x)) for k, x in v.items()}, diff=float(np.median(d)), ci=(float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))), above=int((d > 0).sum())))
C = json.load(open(f"{ROOT}/results/sysimg_coef_physd340c.json")); add("Unseen tasks", "development", [C[i]["pooled"] for i in sorted(C)], [C[i]["task"] for i in sorted(C)])
S = rd("img_score.jsonl")[-1]["per_sys"]; T = sorted(S); add("Sealed systems", "scored once", [S[i]["physd"] for i in T], [S[i]["spec"]["task"] for i in T])
N = [i for i in T if S[i]["spec"]["group"] == "new"]; add("Sealed, new axis values", "block length, disturbance", [S[i]["physd"] for i in N], [S[i]["spec"]["task"] for i in N])
PT = {(r["name"], r["version"]): r for r in rd("pop_transfer.jsonl")}; SPE = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img_enc.json"))}; SPD = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}
SPE.update({s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img_enc2.json"))}); P, tk = [], []
for v in ("dinov2b", "enc_mae", "enc_siglip2"):
    q = PT[(v, "physd")]["per_sys"]; P += [q[i] for i in sorted(q)]; tk += [SPE[i]["task"] for i in sorted(q)]
add("Other encoders", "DINOv2-B, MAE, SigLIP 2", P, tk)
P, tk = [], []
for v in ("h2", "h4", "h8", "w256"):
    q = PT[(f"recipe_{v}", "physd")]["per_sys"]; P += [q[i] for i in sorted(q)]; tk += [SPD[i]["task"] for i in sorted(q)]
add("Other predictor recipes", "history 2, 4, 8; width 256", P, tk)
M = [r for r in rd("msimg_eval.jsonl") if r["version"] == "physd" and r["train"] == "cross"][-1]["per_sys"]; SPM = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_msimg.json"))}
add("Another engine and robot", "ManiSkill", [M[i] for i in sorted(M)], [SPM[i]["task"] for i in sorted(M)])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.15), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.06)); y = np.arange(len(ROWS))[::-1]; a = ax[0]
for yy, r in zip(y, ROWS):
    m = r["med"]; a.plot([m["rr"], m["full"]], [yy, yy], color=OURS_L, lw=3.4, solid_capstyle="butt", zorder=1); a.scatter([m["rr"]], [yy], s=22, color=G3, zorder=3); a.scatter([m["gconst"]], [yy], s=20, marker="D", facecolor="white", edgecolor=ORANGE, lw=0.9, zorder=4)
    a.scatter([m["full"]], [yy], s=30, color=OURS, zorder=5); a.plot([m["oracle"]] * 2, [yy - 0.28, yy + 0.28], color=INK, lw=1.0, zorder=2)
a.set_yticks(y); a.set_yticklabels([f"{r['name']}\n({r['sub']})" for r in ROWS], fontsize=6.6, linespacing=1.05); a.set_ylim(-0.6, len(ROWS) - 0.4); a.set_xlim(0.15, 0.72); a.set_xlabel(r"median $R^2$ over systems"); grid(a, "x")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=G3, ms=4.5, label="residual reuse"), Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=ORANGE, ms=4, label="two source constants"), Line2D([], [], marker="o", ls="", color=OURS, ms=5, label=f"{METHOD} (ours)"), Line2D([], [], marker="|", ls="", color=INK, ms=7, label="best constants (target twins)")],
         loc="upper center", bbox_to_anchor=(0.86, 1.22), ncol=4, fontsize=6.3, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0, frameon=False)
letter(a, "a"); a = ax[1]
for yy, r in zip(y, ROWS):
    a.errorbar([r["diff"]], [yy], xerr=[[r["diff"] - r["ci"][0]], [r["ci"][1] - r["diff"]]], fmt="o", color=OURS, ms=4.2, elinewidth=1.0, capsize=2, zorder=4); a.text(0.262, yy, f"{r['above']}/{r['n']}", fontsize=6.6, va="center", ha="right", color=INK)
a.axvline(0, color=INK2, lw=0.7); a.set_yticks(y); a.set_yticklabels([]); a.set_ylim(-0.6, len(ROWS) - 0.4); a.set_xlim(-0.01, 0.265); a.set_xlabel(f"{METHOD} $-$ residual reuse (median, 95% interval)"); grid(a, "x")
a.text(0.262, len(ROWS) - 0.42, "systems improved", fontsize=6.3, va="bottom", ha="right", color=INK2); letter(a, "b")
save(fig, "fig_transfer_cwm")
for r in ROWS: print(f"{r['name']:28s} n={r['n']:3d} rr {r['med']['rr']:.3f} const {r['med']['gconst']:.3f} prior {r['med']['full']:.3f} best {r['med']['oracle']:.3f} diff {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] above {r['above']}")
