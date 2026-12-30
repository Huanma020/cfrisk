"""Figures of the main text for the CWM population (A93; readout coordinates): fig_plane_cwm, fig_lso_cwm, fig_fewshot_cwm.
Reads results/sysimg_coef_physd.json and results/sysimg_main.jsonl (version physd)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle2 import *
from matplotlib.lines import Line2D
METHOD = "TwinPrior"; FAMS = ["support", "local", "uniform", "flip"]; FC = {"support": TEAL, "local": G3, "uniform": ORANGE, "flip": RED}; FN = {"support": "policy redraw", "local": "local", "uniform": "uniform", "flip": "sign flip"}
SUF = os.environ.get("SUF", ""); R = json.load(open(f"{ROOT}/results/sysimg_coef_physd{SUF}.json")); ids = sorted(R); TASK = {i: R[i]["task"] for i in ids}; NB = 2000
S = {}
for l in open(f"{ROOT}/results/sysimg_main{SUF}.jsonl"):
    d = json.loads(l)
    if d["version"] == "physd": S = {s["id"]: s for s in d["systems"]}
def tci(sids, f, nb=NB, seed=0):
    v = np.array([f(i) for i in sids]); tk = sorted({TASK[i] for i in sids}); ix = {t: [j for j, i in enumerate(sids) if TASK[i] == t] for t in tk}; rs = np.random.default_rng(seed)
    b = [np.median(v[np.concatenate([ix[tk[k]] for k in rs.choice(len(tk), len(tk))])]) for _ in range(nb)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
# ---------------- fig_plane_cwm
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.34)); a = ax[0]
for f in FAMS: a.scatter([R[i][f]["a_star"] for i in ids], [R[i][f]["b_star"] for i in ids], s=5, color=FC[f], alpha=0.55, lw=0, label=FN[f], rasterized=True)
a.scatter([1], [1], marker="s", s=34, color=INK, zorder=5); a.annotate("residual reuse\n(1, 1)", (1, 1), xytext=(1.06, 1.25), fontsize=6.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
a.scatter([0], [1], marker="D", s=28, color=INK, zorder=5); a.annotate("model prediction\n(0, 1)", (0, 1), xytext=(-0.1, 1.3), fontsize=6.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
a.set_xlim(-0.15, 1.45); a.set_ylim(-0.15, 1.5); a.set_xlabel(r"surprise coefficient $\alpha^\star$"); a.set_ylabel(r"effect coefficient $\beta^\star$"); grid(a, "both"); a.legend(loc="lower left", ncol=1, handletextpad=0.2, markerscale=2.4, borderaxespad=0.0, fontsize=6.5, bbox_to_anchor=(0.03, 0.02), scatterpoints=1)
letter(a, "a", f"Best coefficients of {len(ids)} systems", dx=0.07)
for k, (key, lab, t) in enumerate((("a", r"$\alpha$", "Surprise coefficient"), ("b", r"$\beta$", "Effect coefficient"))):
    a = ax[k + 1]; x = np.array([R[i][f][key + "_star"] for f in FAMS for i in ids]); y = np.array([R[i][f][key + "_prior"] for f in FAMS for i in ids]); col = [FC[f] for f in FAMS for i in ids]
    a.plot([-0.1, 1.5], [-0.1, 1.5], color=G2, lw=0.8, ls=(0, (4, 3)), zorder=1); a.scatter(x, y, s=4, c=col, alpha=0.5, lw=0, rasterized=True, zorder=2); ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 3)
    rho = np.corrcoef(x[ok], y[ok])[0, 1]; mae = np.median(np.abs(x[ok] - y[ok])); a.text(0.97, 0.05, f"r = {rho:.2f}\nmedian |error| = {mae:.2f}", transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK2)
    a.set_xlim(-0.15, 1.45); a.set_ylim(-0.15, 1.45); a.set_xlabel(f"best {lab} (needs twins)"); a.set_ylabel(f"{METHOD} {lab} (no twins)"); grid(a, "both"); letter(a, "bc"[k], t, dx=0.09); print(key, "corr", round(rho, 3), "med abs err", round(float(mae), 3))
save(fig, "fig_plane_cwm")
# ---------------- fig_lso_cwm
AX = [("behaviour", "Behaviour data", {"low": "expert", "mixed": "mixed", "high": "noisy", "rand": "random"}), ("H", "Block length (steps)", {h: str(h) for h in sorted({S[i]["H"] for i in ids})}), ("disturbance", "Hidden disturbance", {"none": "none", "step": "step", "episode": "episode"}), ("strength", "Disturbance strength", {0.1: "0.1", 0.3: "0.3", 0.6: "0.6"})]
def row(title, nm, sd, part):
    g = lambda k: np.array([S[i][part][k] for i in sd]); return (title, nm, float(np.median(g("rr"))), float(np.median(g("full"))), float(np.median(g("oracle"))), float(np.median(g("gconst"))), len(sd), tci(sd, lambda i: S[i][part]["rr"]), tci(sd, lambda i: S[i][part]["full"]), tci(sd, lambda i: S[i][part]["full"] - S[i][part]["rr"]))
rows = [row("New tasks", "5 folds", ids, "tasks")]
for axn, title, names in AX:
    for v, nm in names.items(): rows.append(row(title, nm, [i for i in ids if S[i][axn] == v], f"lovo_{axn}"))
fig, a = plt.subplots(figsize=(7.0, 2.4)); xs = []; x = 0; prev = None; cuts = []
for t, *_ in rows:
    if prev is not None and t != prev: x += 0.7; cuts.append(x - 0.85)
    xs.append(x); prev = t; x += 1
for (t, nm, rr, pr, orc, gc, n, crr, cpr, cdf), x in zip(rows, xs):
    a.errorbar([x - 0.17], [rr], yerr=[[rr - crr[0]], [crr[1] - rr]], fmt="none", ecolor=G3, elinewidth=0.8, capsize=1.5, zorder=3); a.errorbar([x + 0.17], [pr], yerr=[[pr - cpr[0]], [cpr[1] - pr]], fmt="none", ecolor=OURS, elinewidth=0.8, capsize=1.5, zorder=4)
    a.plot([x, x], [rr, pr], color=OURS_L, lw=3.2, solid_capstyle="butt", zorder=1); a.scatter([x], [rr], s=20, color=G3, zorder=3); a.scatter([x], [pr], s=26, color=OURS, zorder=5); a.plot([x - 0.32, x + 0.32], [orc, orc], color=INK, lw=0.9, zorder=2); a.scatter([x], [gc], s=16, marker="D", facecolor="white", edgecolor=ORANGE, lw=0.9, zorder=4)
a.set_xticks(xs); a.set_xticklabels([r[1] for r in rows], fontsize=6.5, rotation=28, ha="right", rotation_mode="anchor"); a.set_ylim(0.1, 0.95); a.set_ylabel(r"$R^2$ (median over target systems)"); grid(a)
for c_ in cuts: a.axvline(c_, color=GRID, lw=0.8)
gx = {}
for (t, *_), x in zip(rows, xs): gx.setdefault(t, []).append(x)
for t, v in gx.items(): a.text(np.mean(v), 1.03, t, ha="center", va="bottom", fontsize=7, transform=a.get_xaxis_transform())
a.legend(handles=[Line2D([], [], marker="o", ls="", color=G3, ms=4.5, label="residual reuse"), Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=ORANGE, ms=4, label="two source constants"), Line2D([], [], marker="o", ls="", color=OURS, ms=5, label=f"{METHOD} (ours), no target twins"), Line2D([], [], color=INK, lw=0.9, label="best constants (needs target twins)")], loc="upper right", ncol=4, fontsize=6.3, borderaxespad=0.2, columnspacing=0.9, handletextpad=0.3)
save(fig, "fig_lso_cwm")
for r in rows: print(f"  {r[0]:22s} {r[1]:8s} n={r[6]:3d} rr {r[2]:.3f} const {r[5]:.3f} prior {r[3]:.3f} best {r[4]:.3f} diff CI [{r[9][0]:+.3f},{r[9][1]:+.3f}]")
# ---------------- fig_fewshot_cwm
KS = [10, 30, 100, 300]; P = {i: R[i]["few"] for i in ids}; med = lambda k: float(np.median([P[i][k] for i in ids])); pooled = lambda k: float(np.median([R[i]["pooled"][k] for i in ids]))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw=dict(wspace=0.3, width_ratios=[1.3, 1])); a = ax[0]
a.axhline(pooled("oracle"), color=INK, lw=0.8, ls=(0, (4, 3))); a.text(370, pooled("oracle") + 0.003, "best constants", fontsize=6.5, ha="right", va="bottom")
a.axhline(med("k0"), color=OURS, lw=1.4, label=f"{METHOD} (ours), zero twins"); a.axhline(pooled("rr"), color=G3, lw=1.2, label="residual reuse, zero twins")
for key, col, off in (("target{}", ORANGE, 0.95), ("prior+{}", OURS, 1.05)):
    c_ = [tci(ids, lambda i: P[i][key.format(k)]) for k in KS]; m_ = [med(key.format(k)) for k in KS]; a.errorbar([k * off for k in KS], m_, yerr=[[m - c[0] for m, c in zip(m_, c_)], [c[1] - m for m, c in zip(m_, c_)]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.3, zorder=2)
a.plot(KS, [med(f"target{k}") for k in KS], color=ORANGE, marker="o", ms=3.5, label="target twins only"); a.plot(KS, [med(f"prior+{k}") for k in KS], color=OURS, marker="o", ms=3.5, ls=(0, (3, 1.5)), label=f"{METHOD} + twins (ours)")
a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels(KS); a.minorticks_off(); a.set_xlim(8, 380); a.set_ylim(0.47, 0.66); a.set_xlabel("twin queries from the target system"); a.set_ylabel(r"$R^2$ (median, {} systems)".format(len(ids)) + r""); grid(a); a.legend(loc="lower right", fontsize=6.5, bbox_to_anchor=(1.0, 0.22)); letter(a, "a", "Accuracy against target twins", dx=0.05)
a = ax[1]
def sci(fn, nb=500):
    tk = sorted({TASK[i] for i in ids}); ix = {t: [i for i in ids if TASK[i] == t] for t in tk}; rs = np.random.default_rng(0); o = []
    for _ in range(nb): ss = sum((ix[tk[k]] for k in rs.choice(len(tk), len(tk))), []); o.append(100 * np.mean([fn(i) for i in ss]))
    return np.percentile(o, 2.5), np.percentile(o, 97.5)
for key_, al_ in (("k0", 0.13), ("prior+", 0.09)):
    lh = [sci(lambda i: P[i][key_ if key_ == "k0" else f"prior+{k}"] > P[i][f"target{k}"]) for k in KS]; a.fill_between(KS, [l for l, h in lh], [h for l, h in lh], color=OURS, alpha=al_, lw=0)
s0 = [100 * np.mean([P[i]["k0"] > P[i][f"target{k}"] for i in ids]) for k in KS]; s1 = [100 * np.mean([P[i][f"prior+{k}"] > P[i][f"target{k}"] for i in ids]) for k in KS]
a.plot(KS, s0, color=OURS, marker="o", ms=3.5, label="zero-twin prior beats twins only"); a.plot(KS, s1, color=OURS, ls=(0, (3, 1.5)), marker="o", ms=3.5, label="prior + twins beats twins only")
a.axhline(50, color=G2, lw=0.8, ls=(0, (4, 3))); a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels(KS); a.minorticks_off(); a.set_xlim(8, 380); a.set_ylim(0, 100); a.set_xlabel("twin queries from the target system"); a.set_ylabel("% of systems"); grid(a); a.legend(loc="lower left", fontsize=6.5); letter(a, "b", "How often the prior helps", dx=0.07)
save(fig, "fig_fewshot_cwm")
print("few medians", {k: round(med(k), 3) for k in ["k0"] + [f"target{k}" for k in KS] + [f"prior+{k}" for k in KS]}, "rr", round(pooled("rr"), 3), "oracle", round(pooled("oracle"), 3), "share prior>twins", np.round(s0), "prior+twins>twins", np.round(s1))
