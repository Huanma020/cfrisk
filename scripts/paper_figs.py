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
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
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


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_heldout(F, log):
    au = {}                                              # task -> score -> per-seed AUROC (mean over families)
    for T in TASKS:
        au[T] = {}
        for k in SINGLE + ["meta"]:
            au[T][k] = np.array([np.mean([auroc(d["S"][k], d["e"]) for d in F if d["task"] == T and d["seed"] == s]) for s in range(20, 30)])
    best = {T: max(SINGLE, key=lambda k: au[T][k].mean()) for T in TASKS}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    y = np.arange(len(TASKS))
    for i, T in enumerate(TASKS):
        m, b, ad = au[T]["meta"].mean(), au[T][best[T]].mean(), au[T]["act_dist"].mean()
        a1.plot([b, m], [i, i], color=C_META, alpha=0.35, lw=3, solid_capstyle="round", zorder=1)
        a1.scatter(ad, i, s=22, color=C_ACT, zorder=3, edgecolor="white", lw=0.6)
        a1.scatter(b, i, s=22, color=NEUTRAL, zorder=3, edgecolor="white", lw=0.6)
        a1.scatter(m, i, s=30, color=C_META, zorder=4, edgecolor="white", lw=0.6)
    a1.set_yticks(y, [NAME[T] for T in TASKS]); a1.invert_yaxis(); a1.set_xlim(0.6, 0.94); style(a1, "x")
    a1.set_xlabel("AUROC, top-20% error")
    a1.scatter([], [], s=22, color=C_ACT, label="action distance"); a1.scatter([], [], s=22, color=NEUTRAL, label="best single (oracle)")
    a1.scatter([], [], s=30, color=C_META, label="MetaCFR-S")
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2)
    a1.text(-0.32, 1.02, "(a)", transform=a1.transAxes, fontsize=8)
    rng = np.random.RandomState(0); margins = {}
    for i, T in enumerate(TASKS):
        d = au[T]["meta"] - au[T][best[T]]; margins[T] = d.tolist()
        a2.scatter(i + rng.uniform(-0.17, 0.17, len(d)), d, s=10, color=C_META, alpha=0.75, edgecolor="none", zorder=3)
        a2.plot([i - 0.28, i + 0.28], [d.mean()] * 2, color=INK, lw=1.2, zorder=4)
    a2.axhline(0, color=INK2, lw=0.8); a2.axhline(0.03, color=NEUTRAL, lw=0.8, ls=(0, (3, 2)))
    a2.text(2.42, 0.0306, "0.03 threshold", fontsize=6.5, color=INK2, ha="center", va="bottom")
    a2.set_xticks(range(len(TASKS)), [NAME[T] for T in TASKS], rotation=35, ha="right"); a2.set_xlim(-0.6, 5.6)
    a2.set_ylabel("margin per seed"); style(a2); a2.text(-0.3, 1.02, "(b)", transform=a2.transAxes, fontsize=8)
    save(fig, "fig_heldout"); plt.close(fig)
    log["heldout"] = {"best": best, "margins": margins, "n_pos_seeds": {T: int(np.sum(np.array(margins[T]) > 0)) for T in TASKS}}


def fig_concentration(F, log):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"wspace": 0.35})
    grid = np.linspace(0, 1, 201); share20 = {}
    for T in TASKS:
        cur = []
        for d in [d for d in F if d["task"] == T]:
            e = np.sort(d["e"])[::-1]; c = np.concatenate([[0], np.cumsum(e) / e.sum()])
            cur.append(np.interp(grid, np.linspace(0, 1, len(c)), c))
        cur = np.mean(cur, 0); share20[T] = float(np.interp(0.2, grid, cur))
        a1.plot(grid, cur, color=NEUTRAL, lw=1.0)
    hi, lo = max(share20, key=share20.get), min(share20, key=share20.get)
    for T in (hi, lo):
        a1.annotate(f"{NAME[T]} {share20[T]:.0%}", xy=(0.2, share20[T]), xytext=(0.3, share20[T] - (0.0 if T == hi else 0.07)),
                    fontsize=7, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a1.plot([0, 1], [0, 1], color=GRID, lw=0.8); a1.axvline(0.2, color=INK2, lw=0.7, ls=(0, (3, 2)))
    a1.set_xlabel("fraction of queries (largest error first)"); a1.set_ylabel("share of total error")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1.02); style(a1, "both"); a1.set_title("(a)", loc="left", fontsize=8, x=-0.22)
    cov = np.linspace(0.05, 1, 96); curves = {k: [] for k in ["meta", "ens_contrast", "act_dist", "oracle"]}
    for d in F:
        e = d["e"]; m = e.mean()
        for k in curves:
            s = -e if k == "oracle" else -d["S"][k]               # keep the least risky first
            o = np.argsort(s, kind="stable")[::-1]; cs = np.cumsum(e[o]) / np.arange(1, len(e) + 1)
            curves[k].append(np.interp(cov, np.arange(1, len(e) + 1) / len(e), cs) / m)
    lab = {"meta": "MetaCFR-S", "ens_contrast": "ensemble contrast", "act_dist": "action distance", "oracle": "oracle (true error)"}
    col = {"meta": C_META, "ens_contrast": C_ENS, "act_dist": C_ACT, "oracle": INK}
    for k in ["act_dist", "ens_contrast", "meta", "oracle"]:
        c = np.mean(curves[k], 0)
        a2.plot(cov, c, color=col[k], lw=1.1 if k == "oracle" else 1.6, ls=(0, (3, 2)) if k == "oracle" else "-", label=lab[k])
    a2.axhline(1, color=GRID, lw=0.8)
    a2.set_xlabel("coverage (fraction of queries kept)"); a2.set_ylabel("mean error kept / mean error all")
    a2.set_xlim(0.05, 1); a2.set_ylim(0, 1.05); style(a2, "both"); a2.legend(frameon=False, loc="upper left", handlelength=1.6)
    a2.set_title("(b)", loc="left", fontsize=8, x=-0.22)
    save(fig, "fig_concentration"); plt.close(fig)
    at50 = {k: float(np.interp(0.5, cov, np.mean(curves[k], 0))) for k in curves}
    log["concentration"] = {"share_top20_heldout": share20, "rel_err_at_coverage_0.5": at50}


def fig_downstream(log):
    QO = np.linspace(0.5, 1.0, 26); BG = np.linspace(0.0, 0.08, 33)
    ope = {k: [] for k in ["none", "meta", "ens_contrast", "dec", "oracle_dec"]}; fr = {k: [] for k in ["kappa", "kappa_ens", "kappa_dec", "kappa_oracle", "risk_meta"]}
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
                for nm, r in [("kappa_ens", R["ens_contrast"]), ("kappa_dec", R["dec"]), ("kappa_oracle", R["oracle_dec"])]:
                    pts[nm] = [(np.mean((gh > k) * (r <= q) * (g < 0)), np.mean((gh > k) * (r <= q) * g)) for k in ks for q in qs]
                for nm, P in pts.items():
                    P = np.array(P); fr[nm].append([max([0.0] + list(P[P[:, 0] <= b, 1])) for b in BG])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"wspace": 0.42})
    sty = {"none": (NEUTRAL, "-", "no filtering"), "ens_contrast": (C_ENS, "-", "ensemble contrast"), "meta": (C_META, "-", "MetaCFR-S"),
           "dec": (C_DEC, "-", "decision-aware"), "oracle_dec": (INK, (0, (3, 2)), "oracle")}
    for k in ["none", "meta", "ens_contrast", "dec", "oracle_dec"]:
        c, ls, lb = sty[k]; a1.plot(QO, np.mean(ope[k], 0), color=c, ls=ls, lw=1.1 if k in ("oracle_dec", "none") else 1.6, label=lb)
    a1.set_xlabel("fraction of states kept"); a1.set_ylabel(r"OPE error $|\overline{\hat g}-\overline{g}|$")
    a1.set_xlim(0.5, 1); a1.set_ylim(bottom=0); style(a1, "both"); a1.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, handlelength=1.6, columnspacing=0.8)
    a1.set_title("(a)", loc="left", fontsize=8, x=-0.22)
    sty2 = {"risk_meta": (C_META, "-", r"MetaCFR-S, risk only"), "kappa": (NEUTRAL, "-", r"margin $\hat g>\kappa$"),
            "kappa_ens": (C_ENS, "-", r"$\kappa$ + ensemble contrast"), "kappa_dec": (C_DEC, "-", r"$\kappa$ + decision-aware"),
            "kappa_oracle": (INK, (0, (3, 2)), r"$\kappa$ + oracle")}
    for k in ["risk_meta", "kappa", "kappa_ens", "kappa_dec", "kappa_oracle"]:
        c, ls, lb = sty2[k]; a2.plot(BG, np.mean(fr[k], 0), color=c, ls=ls, lw=1.1 if k in ("kappa_oracle", "kappa") else 1.6, label=lb)
    a2.axvline(0.02, color=GRID, lw=0.8)
    a2.set_xlabel("harmful-adoption rate allowed"); a2.set_ylabel("realised mean gain"); a2.set_xlim(0, 0.08); a2.set_ylim(bottom=0)
    style(a2, "both"); a2.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, handlelength=1.6, columnspacing=0.8)
    a2.set_title("(b)", loc="left", fontsize=8, x=-0.22)
    save(fig, "fig_downstream"); plt.close(fig)
    log["downstream"] = {"ope_mean": {k: float(np.mean(v)) for k, v in ope.items()},
                         "gain_at_0.02": {k: float(np.mean(np.array(v)[:, 8])) for k, v in fr.items()}}


if __name__ == "__main__":
    t0 = time.time(); log = {}
    F = load_final(); fig_heldout(F, log); fig_concentration(F, log); fig_downstream(log)
    print(json.dumps(log, indent=1)[:3000])
    open(os.path.join(ROOT, "results/paper_figs.jsonl"), "a").write(json.dumps(dict(exp="paper_figs", res=log, wall_s=time.time() - t0, **git_info())) + "\n")
