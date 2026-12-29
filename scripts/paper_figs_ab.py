"""Figures for the alpha-beta transport paper: fig_plane (coefficients of 240 systems and their zero-twin prediction),
fig_lso (leave-series-out state R2 by axis value), fig_fewshot (value of target twins). Reads results/sys_coef.json and
results/sys_fewshot.jsonl."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle2 import *
METHOD = "TwinPrior"; FAMS = ["support", "local", "uniform", "flip"]; FC = {"support": TEAL, "local": G3, "uniform": ORANGE, "flip": RED}; FN = {"support": "policy redraw", "local": "local", "uniform": "uniform", "flip": "sign flip"}
C = json.load(open(f"{ROOT}/results/sys_coef.json")); R = C["res"]["taskfold"]; ids = sorted(R)
TASK = {x["id"]: x["task"] for x in json.load(open(f"{ROOT}/data/systems_stage1.json"))}; NB = 2000
def tci(sids, f, nb=NB, seed=0):
    """95% interval of the median of f(sid) by a task-clustered bootstrap: resample tasks with replacement, keep all their systems."""
    v = np.array([f(i) for i in sids]); tk = sorted({TASK[i] for i in sids}); ix = {t: [j for j, i in enumerate(sids) if TASK[i] == t] for t in tk}; rs = np.random.default_rng(seed)
    b = [np.median(v[np.concatenate([ix[tk[k]] for k in rs.choice(len(tk), len(tk))])]) for _ in range(nb)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
# ---------------- fig_plane
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.34))
a = ax[0]
for f in FAMS: a.scatter([R[i][f]["a_star"] for i in ids], [R[i][f]["b_star"] for i in ids], s=5, color=FC[f], alpha=0.55, lw=0, label=FN[f], rasterized=True)
a.scatter([1], [1], marker="s", s=34, color=INK, zorder=5); a.annotate("residual reuse\n(1, 1)", (1, 1), xytext=(1.06, 1.22), fontsize=6.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
a.scatter([0], [1], marker="D", s=28, color=INK, zorder=5); a.annotate("model prediction\n(0, 1)", (0, 1), xytext=(-0.1, 1.3), fontsize=6.5, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
a.set_xlim(-0.15, 1.45); a.set_ylim(-0.15, 1.5); a.set_xlabel(r"surprise coefficient $\alpha^\star$"); a.set_ylabel(r"effect coefficient $\beta^\star$"); grid(a, "both"); a.legend(loc="center left", ncol=1, handletextpad=0.2, markerscale=2.4, borderaxespad=0.0, fontsize=6.5, bbox_to_anchor=(0.03, 0.36), scatterpoints=1)
letter(a, "a", "Best coefficients of 240 systems", dx=0.07)
for k, (key, lab, t) in enumerate((("a", r"$\alpha$", "  Surprise coefficient"), ("b", r"$\beta$", "  Effect coefficient"))):
    a = ax[k + 1]; x = np.array([R[i][f][key + "_star"] for f in FAMS for i in ids]); y = np.array([R[i][f][key + "_prior"] for f in FAMS for i in ids]); col = [FC[f] for f in FAMS for i in ids]
    a.plot([-0.1, 1.5], [-0.1, 1.5], color=G2, lw=0.8, ls=(0, (4, 3)), zorder=1); a.scatter(x, y, s=4, c=col, alpha=0.5, lw=0, rasterized=True, zorder=2); ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 3)
    rho = np.corrcoef(x[ok], y[ok])[0, 1]; mae = np.median(np.abs(x[ok] - y[ok])); a.text(0.97, 0.05, f"r = {rho:.2f}\nmedian |error| = {mae:.2f}", transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK2)
    a.set_xlim(-0.15, 1.45); a.set_ylim(-0.15, 1.45); a.set_xlabel(f"best {lab} (needs twins)"); a.set_ylabel(f"{METHOD} {lab} (no twins)"); grid(a, "both"); letter(a, "bc"[k], t.strip(), dx=0.09)
    print(key, "corr", round(rho, 3), "med abs err", round(float(mae), 3), "per family corr", {f: round(float(np.corrcoef([R[i][f][key + "_star"] for i in ids], [R[i][f][key + "_prior"] for i in ids])[0, 1]), 2) for f in FAMS})
save(fig, "fig_plane")
for f in FAMS: print(f, "alpha* q10/50/90", np.round(np.quantile([R[i][f]["a_star"] for i in ids], [0.1, 0.5, 0.9]), 2), "beta*", np.round(np.quantile([R[i][f]["b_star"] for i in ids], [0.1, 0.5, 0.9]), 2))
pool = lambda i, k, RR=R: float(np.sum([RR[i][f][k] * RR[i][f]["sst"] for f in FAMS]) / np.sum([RR[i][f]["sst"] for f in FAMS]))
print("taskfold pooled medians", {k: round(float(np.median([pool(i, k) for i in ids])), 3) for k in ["r2_oi", "r2_rr", "r2_prior", "r2_const", "r2_oracle"]}, "prior>rr", sum(pool(i, "r2_prior") > pool(i, "r2_rr") for i in ids), "prior>oi", sum(pool(i, "r2_prior") > pool(i, "r2_oi") for i in ids), len(ids))
for f in FAMS: print("  fam", f, {k: round(float(np.median([R[i][f][k] for i in ids])), 3) for k in ["r2_oi", "r2_rr", "r2_prior", "r2_oracle"]}, "prior>rr", sum(R[i][f]["r2_prior"] > R[i][f]["r2_rr"] for i in ids))
# ---------------- fig_lso
F = [json.loads(l) for l in open(f"{ROOT}/results/sys_fewshot.jsonl")]; F = {r["split"]: r["res"] for r in F if r["exp"] == "sys_fewshot2"}
AX = [("behaviour", "Behaviour data", {"low": "expert", "mixed": "mixed", "high": "noisy", "rand": "random"}), ("H", "Block length (steps)", {"1": "1", "4": "4", "8": "8"}), ("disturbance", "Hidden disturbance", {"none": "none", "step": "step", "episode": "episode"}),
      ("wm", "World model", {"default": "default", "small": "small", "frac25": "¼ data", "steps5k": "¼ steps"}), ("obs_noise", "Observation noise", {"0.0": "none", "0.3": "0.3 sd"})]
rows = [("New tasks", "5 folds", float(np.median([pool(i, "r2_rr") for i in ids])), float(np.median([pool(i, "r2_prior") for i in ids])), float(np.median([pool(i, "r2_oracle") for i in ids])), 240, tci(ids, lambda i: pool(i, "r2_rr")), tci(ids, lambda i: pool(i, "r2_prior")), tci(ids, lambda i: pool(i, "r2_prior") - pool(i, "r2_rr")))]
for axn, title, names in AX:
    for v, nm in names.items():
        q = F[f"{axn}={v}"]; P_ = q["per_sys"]; sd = sorted(P_); rows.append((title, nm, q["med"]["rr"], q["med"]["prior"], q["med"]["oracleconst"], q["n"], tci(sd, lambda i: P_[i]["rr"]), tci(sd, lambda i: P_[i]["prior"]), tci(sd, lambda i: P_[i]["prior"] - P_[i]["rr"])))
fig, a = plt.subplots(figsize=(7.0, 2.5)); xs = []; x = 0; prev = None; cuts = []
for t, nm, rr, pr, orc, n, *_ in rows:
    if prev is not None and t != prev: x += 0.7; cuts.append(x - 0.85)
    xs.append(x); prev = t; x += 1
for (t, nm, rr, pr, orc, n, crr, cpr, cdf), x in zip(rows, xs):
    lo = max(rr, -0.25)
    if rr >= -0.25: a.errorbar([x - 0.17], [rr], yerr=[[rr - crr[0]], [crr[1] - rr]], fmt="none", ecolor=G3, elinewidth=0.8, capsize=1.5, zorder=3)
    a.errorbar([x + 0.17], [pr], yerr=[[pr - cpr[0]], [cpr[1] - pr]], fmt="none", ecolor=OURS, elinewidth=0.8, capsize=1.5, zorder=4); a.plot([x, x], [lo, pr], color=OURS_L, lw=3.2, solid_capstyle="butt", zorder=1); a.scatter([x], [lo], s=20, color=G3, zorder=3, marker="v" if rr < -0.25 else "o"); a.scatter([x], [pr], s=26, color=OURS, zorder=4); a.plot([x - 0.32, x + 0.32], [orc, orc], color=INK, lw=0.9, zorder=2)
    if rr < -0.25: a.text(x - 0.22, lo + 0.02, f"{rr:.2f}", fontsize=6, color=INK2, va="bottom", ha="right")
    if False: a.text(x + 0.22, lo + 0.02, f"{rr:.2f}", fontsize=6, color=INK2, va="bottom")
a.set_xticks(xs); a.set_xticklabels([r[1] for r in rows], fontsize=6.5, rotation=28, ha="right", rotation_mode="anchor"); a.set_ylim(-0.3, 1.0); a.set_ylabel(r"state $R^2$ (median over target systems)"); grid(a)
for c_ in cuts: a.axvline(c_, color=GRID, lw=0.8)
gx = {}
for (t, *_), x in zip(rows, xs): gx.setdefault(t, []).append(x)
for t, v in gx.items(): a.text(np.mean(v), 1.03, t, ha="center", va="bottom", fontsize=7, transform=a.get_xaxis_transform())
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([], [], marker="o", ls="", color=G3, ms=4.5, label="residual reuse"), Line2D([], [], marker="o", ls="", color=OURS, ms=5, label=f"{METHOD} (ours), no target twins"), Line2D([], [], color=INK, lw=0.9, label="best constants (needs target twins)")], loc="lower right", ncol=3, fontsize=6.5, borderaxespad=0.2, columnspacing=1.0, handletextpad=0.3, bbox_to_anchor=(1.0, 0.0))
save(fig, "fig_lso"); print("rows", [(r[0], r[1], round(r[2], 3), round(r[3], 3), round(r[4], 3)) for r in rows])
for r in rows: print(f"  CI {r[0]:20s} {r[1]:8s} rr [{r[6][0]:.3f},{r[6][1]:.3f}]  prior [{r[7][0]:.3f},{r[7][1]:.3f}]  prior-rr median diff CI [{r[8][0]:+.3f},{r[8][1]:+.3f}]")
# ---------------- fig_fewshot (behaviour splits: every system once)
P = {}
for v in ["low", "mixed", "high", "rand"]: P.update(F[f"behaviour={v}"]["per_sys"])
KS = [10, 30, 100, 300, 1000]; sid = sorted(P); med = lambda k: float(np.median([P[i][k] for i in sid])); q = lambda k, p: float(np.quantile([P[i][k] for i in sid], p))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw=dict(wspace=0.3, width_ratios=[1.3, 1])); a = ax[0]
a.axhline(med("oracleconst"), color=INK, lw=0.8, ls=(0, (4, 3))); a.text(1150, med("oracleconst") + 0.004, "best constants", fontsize=6.5, ha="right", va="bottom")
a.axhline(med("prior"), color=OURS, lw=1.4, label=f"{METHOD} (ours), zero twins")
a.axhline(med("rr"), color=G3, lw=1.2, label="residual reuse, zero twins")
def ebar(key, col, off):
    c_ = [tci(sid, lambda i: P[i][key.format(k)]) for k in KS]; m_ = [med(key.format(k)) for k in KS]; xo = [k * off for k in KS]
    a.errorbar(xo, m_, yerr=[[m - c[0] for m, c in zip(m_, c_)], [c[1] - m for m, c in zip(m_, c_)]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.3, zorder=2)
ebar("target{}", ORANGE, 0.94); ebar("eb3_{}", OURS, 1.06); ebar("rr+{}", G2, 1.0); cz = {k_: tci(sid, lambda i: P[i][k_]) for k_ in ("prior", "rr", "oracleconst")}; print("zero-twin CIs", {k_: tuple(round(x, 3) for x in v) for k_, v in cz.items()})
a.plot(KS, [med(f"target{k}") for k in KS], color=ORANGE, marker="o", ms=3.5, label="target twins only"); a.plot(KS, [med(f"rr+{k}") for k in KS], color=G2, marker="s", ms=3, label="residual reuse + twins")
a.plot(KS, [med(f"eb3_{k}") for k in KS], color=OURS, marker="o", ms=3.5, ls=(0, (3, 1.5)), label=f"{METHOD} + twins (ours)"); a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels(KS); a.minorticks_off(); a.set_xlim(8, 1250)
a.set_xlabel("twin queries from the target system"); a.set_ylabel(r"state $R^2$ (median, 240 systems)"); grid(a); a.legend(loc="lower right", fontsize=6.5); letter(a, "a", "Accuracy against target twins", dx=0.05)
a = ax[1]; n = len(sid)
def sci(fn, nb=NB):
    tk = sorted({TASK[i] for i in sid}); ix = {t: [i for i in sid if TASK[i] == t] for t in tk}; rs = np.random.default_rng(0); out = []
    for _ in range(nb): ss = sum((ix[tk[k]] for k in rs.choice(len(tk), len(tk))), []); out.append(100 * np.mean([fn(i) for i in ss]))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)
for key_, ls_ in (("prior", "-"), ("eb3_", "--")):
    lo_hi = [sci(lambda i: P[i][key_ if key_ == "prior" else f"eb3_{k}"] > P[i][f"target{k}"], nb=500) for k in KS]; a.fill_between(KS, [l for l, h in lo_hi], [h for l, h in lo_hi], color=OURS, alpha=0.13 if ls_ == "-" else 0.09, lw=0); print("share CI", key_, [(round(l), round(h)) for l, h in lo_hi])
a.plot(KS, [100 * np.mean([P[i]["prior"] > P[i][f"target{k}"] for i in sid]) for k in KS], color=OURS, marker="o", ms=3.5, label="zero-twin prior beats twins only"); a.plot(KS, [100 * np.mean([P[i][f"eb3_{k}"] > P[i][f"target{k}"] for i in sid]) for k in KS], color=OURS, ls=(0, (3, 1.5)), marker="o", ms=3.5, label="prior + twins beats twins only")
a.axhline(50, color=G2, lw=0.8, ls=(0, (4, 3))); a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels(KS); a.minorticks_off(); a.set_ylim(0, 100); a.set_xlabel("twin queries from the target system"); a.set_ylabel("% of systems"); grid(a); a.legend(loc="upper right", fontsize=6.5); letter(a, "b", "How often the prior helps", dx=0.07)
save(fig, "fig_fewshot")
print("fewshot medians", {k: round(med(k), 3) for k in ["rr", "prior", "priorconst", "oracleconst"] + [f"target{k}" for k in KS] + [f"eb3_{k}" for k in KS] + [f"rr+{k}" for k in KS]})
print("prior>target %", [round(100 * np.mean([P[i]["prior"] > P[i][f"target{k}"] for i in sid])) for k in KS], "eb3>target %", [round(100 * np.mean([P[i][f"eb3_{k}"] > P[i][f"target{k}"] for i in sid])) for k in KS])
print("gap closed (median of systems)", round(float(np.median([(P[i]["prior"] - P[i]["rr"]) / max(P[i]["oracleconst"] - P[i]["rr"], 1e-6) for i in sid])), 3))
