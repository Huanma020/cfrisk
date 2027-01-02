"""Figure fig_strength: improvement of the prior over residual reuse against the strength of the system's own model
(R2 of the model prediction alone), readout coordinates, every system on which the image-trained prior was evaluated without
its task among the sources: development (340, task folds), sealed (120), long-block systems (80, A114) and other encoders (180).
(a) one point per system with binned medians; (b) medians per strength bin: residual reuse, alpha-only, prior, best constants.
Reads results/sysimg_coef_physd340c.json, img_score.jsonl, pop_transfer.jsonl.  Prints the numbers used in the text."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle2 import *
from matplotlib.lines import Line2D
rd = lambda n: [json.loads(l) for l in open(f"{ROOT}/results/{n}")]; G = []
C = json.load(open(f"{ROOT}/results/sysimg_coef_physd340c.json")); G.append(("development (340)", G2, [C[i]["pooled"] for i in sorted(C)]))
S = rd("img_score.jsonl")[-1]["per_sys"]; G.append(("sealed (120)", OURS, [S[i]["physd"] for i in sorted(S)]))
PT = {(r["name"], r["version"]): r for r in rd("pop_transfer.jsonl")}
if ("longblock", "physd") in PT: q = PT[("longblock", "physd")]["per_sys"]; G.append((f"long blocks ({len(q)})", ORANGE, [q[i] for i in sorted(q)]))
P = []
for v in ("dinov2b", "enc_mae", "enc_siglip2"): q = PT[(v, "physd")]["per_sys"]; P += [q[i] for i in sorted(q)]
G.append(("other encoders (180)", TEAL, P))
A = [p for _, _, P in G for p in P]; x = np.array([p["oi"] for p in A]); d = np.array([p["full"] - p["rr"] for p in A]); ED = [-np.inf, 0, 0.2, 0.4, 0.6, np.inf]; LAB = ["< 0", "0 to 0.2", "0.2 to 0.4", "0.4 to 0.6", "> 0.6"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 1.62), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.24)); a = ax[0]
for name, col, P in G: a.scatter([max(p["oi"], -0.6) for p in P], [p["full"] - p["rr"] for p in P], s=5, color=col, alpha=0.55, lw=0, label=name, zorder=3 if col != G2 else 2)
a.axhline(0, color=INK2, lw=0.7); a.set_xlim(-0.62, 0.95); a.set_ylim(-0.12, 0.45); a.set_xlabel(r"$R^2$ of the system's model prediction alone"); a.set_ylabel("TwinPrior $-$ residual reuse"); grid(a)
xm, ym = [], []
for k in range(5): m = (x > ED[k]) & (x <= ED[k + 1]); xm.append(np.median(np.clip(x[m], -0.6, None))); ym.append(np.median(d[m]))
a.plot(xm, ym, color=INK, lw=1.2, marker="s", ms=3, zorder=5, label="median per bin"); a.legend(loc="upper right", fontsize=6.2, handletextpad=0.2, borderaxespad=0.1, markerscale=1.6); letter(a, "a")
a = ax[1]; w = 0.2; K = [("rr", G3, "residual reuse"), ("alearn_b1", ORANGE_L, r"learned $\alpha$ only"), ("full", OURS, "TwinPrior (ours)"), ("oracle", INK, "best constants")]; print(f"{len(A)} systems")
for k in range(5):
    m = (x > ED[k]) & (x <= ED[k + 1]); Pm = [p for p, mm in zip(A, m) if mm]; med = {kk: float(np.median([p[kk] for p in Pm])) for kk, _, _ in K}
    for j, (kk, col, _) in enumerate(K[:3]): a.bar(k + (j - 1) * w, med[kk], w * 0.92, color=col, zorder=3)
    a.plot([k - 1.5 * w, k + 1.5 * w], [med["oracle"]] * 2, color=INK, lw=1.0, zorder=4); ab = sum(p["full"] > p["rr"] for p in Pm); a.text(k, max(med.values()) + 0.02, f"{ab}/{len(Pm)}", ha="center", va="bottom", fontsize=6.3)
    print(f"model R2 {LAB[k]:11s} n={len(Pm):3d} reuse {med['rr']:.3f} alpha-only {med['alearn_b1']:.3f} prior {med['full']:.3f} best {med['oracle']:.3f} above reuse {ab} above alpha-only {sum(p['full'] > p['alearn_b1'] for p in Pm)} median diff {np.median([p['full'] - p['rr'] for p in Pm]):+.3f}")
a.set_xticks(range(5)); a.set_xticklabels(LAB); a.set_xlabel(r"$R^2$ of the model prediction alone"); a.set_ylabel(r"median $R^2$"); a.set_ylim(0, 1.0); grid(a)
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in K[:3]] + [Line2D([], [], color=INK, lw=1.0)], labels=[l for _, _, l in K], loc="upper left", ncol=2, fontsize=6.2, handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1); letter(a, "b")
save(fig, "fig_strength")
for name, _, P in G: xx = np.array([p["oi"] for p in P]); dd = np.array([p["full"] - p["rr"] for p in P]); s = xx >= 0.4; print(f"{name}: model R2 >= 0.4 on {int(s.sum())}; there prior above reuse {int((dd[s] > 0).sum())}, median diff {np.median(dd[s]) if s.any() else float('nan'):+.3f}")
