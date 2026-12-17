"""PROTOCOL_FINAL report on held-out seeds 20-29: primary criterion (margin >= 0.03 on >= 4/6 vs the oracle-best score
of the PROTOCOL_G3 list, nAURC lower on >= 4/6) and HANDOFF G4 (per task paired t over seeds, Holm over 6 tasks) vs the
oracle-best single score and vs ens_contrast. Fair baselines reported."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from scipy import stats
from detect.meta import load, G3_LIST, unit_rank
from cfrisk_synth import auroc, naurc
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_final")
ap.add_argument("--pred_tag", default="final"); ap.add_argument("--seeds", default="20,21,22,23,24,25,26,27,28,29")
ap.add_argument("--out", default="results/final.jsonl"); a = ap.parse_args(); SEEDS = [int(x) for x in a.seeds.split(",")]
EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; rng = np.random.default_rng(0)
R = [d for d in load(a.dump) if d["task"] in EVAL and d["seed"] in SEEDS]
def sc(d, k):
    if k == "meta": return sum(unit_rank(np.load(f"/var/tmp/cfrisk/preds/{p}_{a.pred_tag}/{d['task']}_s{d['seed']}_{d['family']}.npy")) for p in a.preds)
    if k == "rankavg": return sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"])
    return d["X"][:, d["names"].index(k)]
K = ["meta"] + G3_LIST; out = {}; pv = {"oracle": [], "ens": []}
for T in EVAL:
    te = [d for d in R if d["task"] == T]; seeds = sorted(set(d["seed"] for d in te))
    A = {k: {s: np.mean([auroc(sc(d, k), d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for d in te if d["seed"] == s]) for s in seeds} for k in K}
    N = {k: float(np.mean([naurc(sc(d, k), d["e_rr"], rng) for d in te])) for k in K}
    mA = {k: float(np.mean(list(A[k].values()))) for k in K}; b = max(G3_LIST, key=lambda k: mA[k])
    dif_b = [A["meta"][s] - A[b][s] for s in seeds]; dif_e = [A["meta"][s] - A["ens_contrast"][s] for s in seeds]
    t_b = stats.ttest_1samp(dif_b, 0.0); t_e = stats.ttest_1samp(dif_e, 0.0)
    out[T] = dict(n_seeds=len(seeds), auroc=mA, naurc=N, best=b, margin=mA["meta"] - mA[b], naurc_pass=N["meta"] < min(N[k] for k in G3_LIST),
                  t_vs_best=float(t_b.statistic), p_vs_best=float(t_b.pvalue), t_vs_ens=float(t_e.statistic), p_vs_ens=float(t_e.pvalue))
    pv["oracle"].append(t_b.pvalue); pv["ens"].append(t_e.pvalue)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj
for key, name in [("oracle", "best"), ("ens", "ens")]:
    adj = holm(np.array(pv[key]))
    for T, q in zip(EVAL, adj): out[T][f"p_holm_vs_{name}"] = float(q)
n_m = sum(o["margin"] >= 0.03 for o in out.values()); n_n = sum(o["naurc_pass"] for o in out.values())
g4_pos = sum(o["p_holm_vs_best"] < 0.05 and o["margin"] > 0 for o in out.values()); g4_neg = sum(o["p_holm_vs_best"] < 0.05 and o["margin"] < 0 for o in out.values())
print("| task | MetaCFR-S | oracle best | margin | ens_contrast | act_dist | nAURC pass | p_Holm vs best | p_Holm vs ens |\n|---|---|---|---|---|---|---|---|---|")
for T, o in out.items():
    print(f"| {T} | {o['auroc']['meta']:.3f} | {o['best']} {o['auroc'][o['best']]:.3f} | {o['margin']:+.3f} | {o['auroc']['ens_contrast']:.3f} | {o['auroc']['act_dist']:.3f} | {o['naurc_pass']} | {o['p_holm_vs_best']:.3g} | {o['p_holm_vs_ens']:.3g} |")
print(f"\nPRIMARY: margin >= 0.03 on {n_m}/6, nAURC lower on {n_n}/6 -> {'PASS' if n_m >= 4 and n_n >= 4 else 'FAIL'}")
print(f"G4 (vs oracle best, Holm 0.05): significantly positive {g4_pos}/6, significantly negative {g4_neg}/6 -> {'PASS' if g4_pos >= 3 and g4_neg == 0 else 'FAIL'}")
open(os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out, "a").write(json.dumps(dict(exp="final", preds=a.preds, per_task=out, n_margin=n_m, n_naurc=n_n,
    primary=bool(n_m >= 4 and n_n >= 4), g4_pos=g4_pos, g4_neg=g4_neg, **git_info())) + "\n")
