"""Paper figures (evaluation only; twin outcomes are used to SCORE, never as detector inputs).
Reads saved dumps and predictions, writes PDFs to paper/figures/ and one provenance line to results/paper_figs.jsonl.
  fig_heldout.pdf     (a) AUROC dot plot per task, (b) per-seed margin over the oracle-best single score   [seeds 20-29]
  fig_concentration.pdf (a) error concentration curves, (b) selective risk curves pooled over tasks          [seeds 20-29]
  fig_downstream.pdf  (a) selective OPE error vs keep fraction, (b) harm-constrained gain frontier           [tune seeds 0-4]
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from provenance import git_info

OUT = os.path.join(ROOT, "paper", "figures"); os.makedirs(OUT, exist_ok=True)
TASKS = ["can", "lift", "square", "liftpeg", "pokecube", "pullcube"]
NAME = {"can": "Can", "lift": "Lift", "square": "Square", "liftpeg": "LiftPeg", "pokecube": "PokeCube", "pullcube": "PullCube"}
FAMS = ["support", "local", "uniform", "flip"]
SINGLE = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord", "rankavg"]
# validated default categorical slots 1-3 (dataviz palette.md, all-pairs safe), neutral inks for text and reference marks
C_META, C_ENS, C_ACT, C_DEC = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.family": "Nimbus Sans", "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
                     "mathtext.bf": "Nimbus Sans:bold", "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.linewidth": 0.6, "font.size": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "pdf.fonttype": 42})
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def auroc(score, e, top=0.2):
    y = e >= np.quantile(e, 1 - top); r = rk(score) * (len(score) - 1) + 1
    n1, n0 = y.sum(), (~y).sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def scores_from_dump(z, names):
    X = z["X"]; S = {k: X[:, names.index(k)] for k in SINGLE if k in names}
    S["rankavg"] = sum(rk(X[:, names.index(k)]) for k in ["ens_contrast", "contrast_norm", "ilo_coord"]); return S


def load_final():
    """Per task, seed, family: e_rr, single scores and MetaCFR-S (rank average of saved C2 and C3v3 predictions)."""
    F = []
    for T in TASKS:
        for s in range(20, 30):
            for f in FAMS:
                z = np.load(f"/var/tmp/cfrisk/dump_final/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]
                S = scores_from_dump(z, n)
                S["meta"] = rk(np.load(f"/var/tmp/cfrisk/preds/C2_final/{T}_s{s}_{f}.npy")) + rk(np.load(f"/var/tmp/cfrisk/preds/C3v3_final/{T}_s{s}_{f}.npy"))
                F.append(dict(task=T, seed=s, fam=f, e=z["e_rr"], S=S))
    return F


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    prev = os.environ.get("CFRISK_FIG_PREVIEW")
    if prev: fig.savefig(f"{prev}/{name}.png", bbox_inches="tight", dpi=220)


def ptitle(ax, letter, text, x=-0.2):
    """Bold panel letter followed by a short panel title, left-aligned above the axes."""
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=8.5, weight="bold", ha="left", va="bottom")
    ax.text(x + 0.075, 1.04, text, transform=ax.transAxes, fontsize=7.5, weight="bold", ha="left", va="bottom", color="#191919")


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_heldout(F, log):
    au = {}                                              # task -> score -> per-seed AUROC (mean over families)
    for T in TASKS:
        au[T] = {}
        for k in SINGLE + ["meta"]:
            au[T][k] = np.array([np.mean([auroc(d["S"][k], d["e"]) for d in F if d["task"] == T and d["seed"] == s]) for s in range(20, 30)])
    best = {T: max(SINGLE, key=lambda k: au[T][k].mean()) for T in TASKS}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.0), sharey=True, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.10})
    y = np.arange(len(TASKS))
    a1.text(0.7615, -0.82, "act. dist.", fontsize=6.2, color=INK2, ha="left", va="center")
    for i, T in enumerate(TASKS):
        m, b, ad = au[T]["meta"].mean(), au[T][best[T]].mean(), au[T]["act_dist"].mean()
        a1.plot([b, m], [i, i], color=C_META, alpha=0.45, lw=2.4, solid_capstyle="butt", zorder=1)
        a1.scatter(b, i, s=26, color=NEUTRAL, zorder=3, edgecolor="white", lw=0.7)
        a1.scatter(m, i, s=32, color=C_META, zorder=4, edgecolor="white", lw=0.7)
        a1.text(m + 0.006, i, f"+{m - b:.3f}", fontsize=6.5, color=INK2, va="center")
        a1.text(0.7615, i, f"{ad:.2f}", fontsize=6.5, color=INK2, va="center", ha="left")     # simplest baseline, off-scale
    a1.set_yticks(y, [NAME[T] for T in TASKS]); a1.set_ylim(len(TASKS) - 0.5, -1.05); a1.set_xlim(0.76, 0.945); style(a1, "x")
    a1.axvline(0.7775, color=GRID, lw=0.6); a1.set_xticks([0.8, 0.85, 0.9])
    a1.set_xlabel("AUROC, top-20% error (mean over seeds)")
    h = [a1.scatter([], [], s=26, color=NEUTRAL), a1.scatter([], [], s=32, color=C_META)]
    fig.legend(h, ["best single score (chosen per task after seeing results)", "MetaCFR-S"], loc="lower center", bbox_to_anchor=(0.5, 0.96),
               ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.6)
    ptitle(a1, "a", "AUROC per task", x=-0.25)
    rng = np.random.RandomState(0); margins = {}
    for i, T in enumerate(TASKS):
        d = au[T]["meta"] - au[T][best[T]]; margins[T] = d.tolist()
        a2.scatter(d, i + rng.uniform(-0.2, 0.2, len(d)), s=11, color=C_META, alpha=0.75, edgecolor="none", zorder=3)
        a2.plot([d.mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.3, zorder=4)
    a2.axvline(0, color=INK2, lw=0.8); a2.axvline(0.03, color=NEUTRAL, lw=0.8, ls=(0, (3, 2)))
    a2.text(0.0315, -0.82, "0.03 threshold", fontsize=6.2, color=INK2, ha="left", va="center")
    a2.set_xlim(-0.004, 0.068); a2.set_xlabel("margin over best single score, per seed"); style(a2, "x")
    a2.tick_params(axis="y", length=0); ptitle(a2, "b", "Margin of MetaCFR-S, per seed", x=-0.04)
    save(fig, "fig_heldout"); plt.close(fig)
    log["heldout"] = {"best": best, "margins": margins, "n_pos_seeds": {T: int(np.sum(np.array(margins[T]) > 0)) for T in TASKS}}


def fig_concentration(F, log):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"wspace": 0.35})
    grid = np.linspace(0, 1, 201); share20 = {}; allc = []
    for T in TASKS:
        cur = []
        for d in [d for d in F if d["task"] == T]:
            e = np.sort(d["e"])[::-1]; c = np.concatenate([[0], np.cumsum(e) / e.sum()])
            cur.append(np.interp(grid, np.linspace(0, 1, len(c)), c))
        cur = np.mean(cur, 0); share20[T] = float(np.interp(0.2, grid, cur)); allc.append(cur)
    allc = np.array(allc); hi, lo = max(share20, key=share20.get), min(share20, key=share20.get)
    a1.fill_between(grid, allc.min(0), allc.max(0), color=C_META, alpha=0.18, lw=0, label="range over the six tasks")
    a1.plot(grid, allc.mean(0), color=C_META, lw=1.4, label="mean over tasks")
    a1.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8, ls=(0, (3, 2)))
    a1.text(0.775, 0.835, "all errors equal", fontsize=6.5, color=INK2, rotation=33, rotation_mode="anchor", ha="center", va="bottom")
    a1.plot([0.2, 0.2], [0, share20[hi]], color=INK2, lw=0.7, ls=(0, (2, 2)))
    a1.annotate(f"top 20% of queries:\n{share20[lo]:.0%} ({NAME[lo]}) to {share20[hi]:.0%} ({NAME[hi]})\nof the total error", xy=(0.2, (share20[lo] + share20[hi]) / 2),
                xytext=(0.48, 0.34), fontsize=6.6, color=INK, va="center", linespacing=1.15, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a1.set_xlabel("fraction of queries (largest error first)"); a1.set_ylabel("share of total error")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1.02); style(a1, "both"); ptitle(a1, "a", "Errors are concentrated", x=-0.22)
    a1.legend(frameon=False, loc="lower right", fontsize=6.6, handlelength=1.4)
    cov = np.linspace(0.05, 1, 96); curves = {k: [] for k in ["meta", "ens_contrast", "act_dist", "oracle"]}
    for d in F:
        e = d["e"]; m = e.mean()
        for k in curves:
            s = -e if k == "oracle" else -d["S"][k]               # keep the least risky first
            o = np.argsort(s, kind="stable")[::-1]; cs = np.cumsum(e[o]) / np.arange(1, len(e) + 1)
            curves[k].append(np.interp(cov, np.arange(1, len(e) + 1) / len(e), cs) / m)
    lab = {"meta": "MetaCFR-S", "ens_contrast": "ensemble contrast", "act_dist": "action distance", "oracle": "oracle (ranks by true error)"}
    col = {"meta": C_META, "ens_contrast": C_ENS, "act_dist": C_ACT, "oracle": INK}
    for k in ["act_dist", "ens_contrast", "meta", "oracle"]:
        c = np.mean(curves[k], 0)
        a2.plot(cov, c, color=col[k], lw=1.1 if k == "oracle" else 1.6, ls=(0, (3, 2)) if k == "oracle" else "-", label=lab[k])
    a2.axhline(1, color=GRID, lw=0.8)
    a2.set_xlabel("coverage (fraction of queries kept)"); a2.set_ylabel("mean error of kept queries\n(relative to all queries)")
    a2.set_xlim(0.05, 1); a2.set_ylim(0, 1.05); style(a2, "both"); a2.legend(frameon=False, loc="upper left", handlelength=1.6)
    ptitle(a2, "b", "Selective risk", x=-0.22)
    save(fig, "fig_concentration"); plt.close(fig)
    at50 = {k: float(np.interp(0.5, cov, np.mean(curves[k], 0))) for k in curves}
    log["concentration"] = {"share_top20_heldout": share20, "rel_err_at_coverage_0.5": at50}


def fig_downstream(log):
    QO = np.linspace(0.5, 1.0, 26); BG = np.linspace(0.0, 0.08, 33)
    ope = {k: [] for k in ["none", "meta", "ens_contrast", "dec", "oracle_dec"]}; fr = {k: [] for k in ["kappa", "kappa_meta", "kappa_ens", "kappa_dec", "kappa_oracle", "risk_meta"]}
    for T in TASKS:
        for s in range(0, 5):
            for f in FAMS:
                z = np.load(f"/var/tmp/cfrisk/dump_dec/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]
                g, gh = z["g"], z["gh"]
                R = {"none": np.zeros(len(g)), "ens_contrast": rk(z["X"][:, n.index("ens_contrast")]), "oracle_dec": rk(np.abs(gh - g)),
                     "meta": rk(rk(np.load(f"/var/tmp/cfrisk/preds/C2_tune/{T}_s{s}_{f}.npy")) + rk(np.load(f"/var/tmp/cfrisk/preds/C3v3_tune/{T}_s{s}_{f}.npy"))),
                     "dec": rk(np.load(f"/var/tmp/cfrisk/preds/DEC_tune/{T}_s{s}_{f}.npy"))}
                for k in ope:
                    ope[k].append([abs(gh.mean() - g.mean()) if k == "none" else abs(gh[R[k] <= q].mean() - g[R[k] <= q].mean()) for q in QO])
                ks = np.quantile(gh, np.linspace(0, 0.99, 34)); qs = np.linspace(0.05, 1, 20)
                pts = {"kappa": [(np.mean((gh > k) * (g < 0)), np.mean((gh > k) * g)) for k in np.quantile(gh, np.linspace(0, 0.995, 100))],
                       "risk_meta": [(np.mean((gh > 0) * (R["meta"] <= q) * (g < 0)), np.mean((gh > 0) * (R["meta"] <= q) * g)) for q in np.linspace(0.01, 1, 100)]}
                for nm, r in [("kappa_meta", R["meta"]), ("kappa_ens", R["ens_contrast"]), ("kappa_dec", R["dec"]), ("kappa_oracle", R["oracle_dec"])]:
                    pts[nm] = [(np.mean((gh > k) * (r <= q) * (g < 0)), np.mean((gh > k) * (r <= q) * g)) for k in ks for q in qs]
                for nm, P in pts.items():
                    P = np.array(P); fr[nm].append([max([0.0] + list(P[P[:, 0] <= b, 1])) for b in BG])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.05), gridspec_kw={"wspace": 0.32})
    sty = {"none": (NEUTRAL, "-", 1.2), "meta": (C_META, "-", 1.3), "ens_contrast": (C_ENS, "-", 1.3), "dec": (C_DEC, "-", 2.0), "oracle_dec": (INK, (0, (3, 2)), 1.1)}
    LAB = {"none": "no risk score", "meta": "MetaCFR-S", "ens_contrast": "ensemble contrast", "dec": "decision-aware", "oracle_dec": "oracle"}
    for k in ["none", "meta", "ens_contrast", "dec", "oracle_dec"]:
        c, ls, lw = sty[k]; a1.plot(QO, np.mean(ope[k], 0), color=c, ls=ls, lw=lw, label=LAB[k])
    a1.set_xlabel("fraction of states kept"); a1.set_ylabel("error of the estimated mean gain")
    a1.set_xlim(0.5, 1); a1.set_ylim(0, 0.33); style(a1, "both"); ptitle(a1, "a", "Selective off-policy evaluation", x=-0.2)
    m2 = {"kappa": "none", "kappa_meta": "meta", "kappa_ens": "ens_contrast", "kappa_dec": "dec", "kappa_oracle": "oracle_dec"}
    for k in ["kappa", "kappa_meta", "kappa_ens", "kappa_dec", "kappa_oracle"]:
        c, ls, lw = sty[m2[k]]; a2.plot(BG, np.mean(fr[k], 0), color=c, ls=ls, lw=min(lw, 1.5))
    a2.plot(BG, np.mean(fr["risk_meta"], 0), color=C_META, ls=(0, (1, 1.5)), lw=1.3)
    a2.text(0.079, 0.030, "MetaCFR-S\nwithout the margin", fontsize=6.5, color=INK2, ha="right", va="top", linespacing=1.1)
    a2.text(0.079, 0.0645, "realisable scores $\\approx$ margin alone", fontsize=6.5, color=INK2, ha="right", va="bottom")
    a2.set_xlabel("harmful-adoption rate allowed"); a2.set_ylabel("realised mean gain"); a2.set_xlim(0, 0.08); a2.set_ylim(0, 0.08)
    style(a2, "both"); ptitle(a2, "b", "Adopting alternative actions", x=-0.2)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=5, frameon=False, handlelength=1.8, columnspacing=1.3)
    save(fig, "fig_downstream"); plt.close(fig)
    log["downstream"] = {"ope_mean": {k: float(np.mean(v)) for k, v in ope.items()},
                         "gain_at_0.02": {k: float(np.mean(np.array(v)[:, 8])) for k, v in fr.items()}}


if __name__ == "__main__":
    t0 = time.time(); log = {}
    F = load_final(); fig_heldout(F, log); fig_concentration(F, log); fig_downstream(log)
    print(json.dumps(log, indent=1)[:3000])
    open(os.path.join(ROOT, "results/paper_figs.jsonl"), "a").write(json.dumps(dict(exp="paper_figs", res=log, wall_s=time.time() - t0, **git_info())) + "\n")
