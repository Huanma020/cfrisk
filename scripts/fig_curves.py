"""fig_concentration in the round-2 style (evaluation only; twin outcomes SCORE, they are never detector inputs).
(a) per-task error concentration curves, (b) selective risk of MetaCFR-S, two single scores and the oracle.
Parametrised so the same code draws dev previews and the held-out figure:
  --dump DIR --preds_c2 TAG --preds_c3 TAG --seeds 40-49 --name fig_concentration [--preview_only]
Appends one provenance line to results/paper_figs.jsonl unless --preview_only."""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import figstyle as fs
from figstyle import C, NAME, plt
from provenance import git_info

TASKS = ["lift", "can", "square", "pullcube", "pokecube", "liftpeg"]; FAMS = ["support", "local", "uniform", "flip"]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)
p = argparse.ArgumentParser()
p.add_argument("--dump", default="/var/tmp/cfrisk/dump_final3"); p.add_argument("--preds", default="/var/tmp/cfrisk/preds")
p.add_argument("--preds_c2", default="C2_final3"); p.add_argument("--preds_c3", default="C3v3_final3")
p.add_argument("--seeds", default="40-49"); p.add_argument("--name", default="fig_concentration"); p.add_argument("--preview_only", action="store_true")
a = p.parse_args(); s0, s1 = map(int, a.seeds.split("-")); t0 = time.time()

F = []
for T in TASKS:
    for s in range(s0, s1 + 1):
        for f in FAMS:
            z = np.load(f"{a.dump}/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]; X = z["X"]
            S = {k: X[:, n.index(k)] for k in ["act_dist", "ens_contrast"]}
            S["meta"] = rk(np.load(f"{a.preds}/{a.preds_c2}/{T}_s{s}_{f}.npy")) + rk(np.load(f"{a.preds}/{a.preds_c3}/{T}_s{s}_{f}.npy"))
            F.append(dict(task=T, e=z["e_rr"], S=S))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"wspace": 0.42})
g = np.linspace(0, 1, 201); share = {}; allc = []
for T in TASKS:
    cur = []
    for d in [d for d in F if d["task"] == T]:
        e = np.sort(d["e"])[::-1]; c = np.concatenate([[0], np.cumsum(e) / e.sum()]); cur.append(np.interp(g, np.linspace(0, 1, len(c)), c))
    cur = np.mean(cur, 0); share[T] = float(np.interp(0.2, g, cur)); allc.append(cur)
    a1.plot(g, cur, color=C["meta"], lw=0.7, alpha=0.45)
allc = np.array(allc); hi, lo = max(share, key=share.get), min(share, key=share.get)
a1.plot([], [], color=C["meta"], lw=0.7, alpha=0.6, label="single task")
a1.plot(g, allc.mean(0), color=C["meta"], lw=1.8, label="mean of six tasks")
a1.plot([0, 1], [0, 1], color=C["neutral"], lw=0.8, ls=(0, (3, 2)), label="all errors equal")
a1.plot([0.2, 0.2], [0, share[hi]], color=C["ink2"], lw=0.7, ls=(0, (1.5, 1.5)))
a1.annotate(f"top 20% of queries carry\n{share[lo]:.0%}–{share[hi]:.0%} of the error", xy=(0.2, (share[lo] + share[hi]) / 2), xytext=(0.36, 0.47),
            fontsize=7, style="italic", color=C["ink2"], va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=C["ink2"], lw=0.6))
a1.set_xlabel("Fraction of queries, largest error first"); a1.set_ylabel("Share of total error")
a1.set_xlim(0, 1); a1.set_ylim(0, 1.02); a1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1]); fs.grid(a1, "both"); fs.panel(a1, "a", "Errors are concentrated")
a1.legend(loc="lower right", handlelength=1.5, borderaxespad=0.2, labelspacing=0.25)

cov = np.linspace(0.05, 1, 96); cur = {k: [] for k in ["act_dist", "ens_contrast", "meta", "oracle"]}
for d in F:
    e = d["e"]; m = e.mean(); k_ = np.arange(1, len(e) + 1)
    for k in cur:
        o = np.argsort(e if k == "oracle" else d["S"][k], kind="stable")          # keep the least risky first
        cur[k].append(np.interp(cov, k_ / len(e), np.cumsum(e[o]) / k_) / m)
M = {k: np.mean(v, 0) for k, v in cur.items()}
lab = {"meta": "MetaCFR-S (ours)", "ens_contrast": "Ensemble contrast", "act_dist": "Action distance", "oracle": "Oracle (true error)"}
sty = {"act_dist": dict(color=C["act"], lw=1.4), "ens_contrast": dict(color=C["ens"], lw=1.4), "meta": dict(color=C["meta"], lw=2.0),
       "oracle": dict(color=C["ink"], lw=1.0, ls=(0, (3, 2)))}
a2.fill_between(cov, M["oracle"], M["meta"], color=C["meta_fill"], alpha=0.35, lw=0)
for k in ["act_dist", "ens_contrast", "meta", "oracle"]: a2.plot(cov, M[k], label=lab[k], **sty[k])
a2.axhline(1, color=C["neutral"], lw=0.7, ls=(0, (1.5, 1.5)))
at50 = {k: float(np.interp(0.5, cov, M[k])) for k in M}
a2.plot([0.5], [at50["meta"]], "o", ms=3.6, mfc="white", mec=C["meta"], mew=1.1, zorder=5)
a2.annotate(f"{at50['meta']:.2f}× at 50%", xy=(0.5, at50["meta"]), xytext=(0.56, at50["meta"] - 0.17), fontsize=7, color=C["meta"], fontweight="bold", va="center")
a2.set_xlabel("Coverage (fraction of queries kept)"); a2.set_ylabel("Error of kept queries\n(relative to all)")
a2.set_xlim(0.05, 1); a2.set_ylim(0, 1.08); a2.set_xticks([0.2, 0.4, 0.6, 0.8, 1]); fs.grid(a2, "both"); fs.panel(a2, "b", "Selective risk")
a2.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
if a.preview_only:
    fig.savefig(os.path.join(os.environ["CFRISK_FIG_PREVIEW"], a.name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=300)
else:
    fs.save(fig, a.name)
    rec = dict(exp="fig_curves", name=a.name, dump=a.dump, seeds=a.seeds, preds=[a.preds_c2, a.preds_c3], res=dict(share_top20=share, rel_err_at_coverage_0_5=at50),
               wall_s=time.time() - t0, **git_info())
    open(os.path.join(ROOT, "results", "paper_figs.jsonl"), "a").write(json.dumps(rec) + "\n")
print(json.dumps(dict(share_top20=share, at50=at50)))
