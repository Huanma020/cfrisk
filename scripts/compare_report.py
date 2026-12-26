"""Generic paired comparison (A31/A32): a rank-averaged stack of saved predictions vs (i) the oracle-best single score
of the PROTOCOL_G3 list and (ii) optional learned baselines (other saved predictions). Per task: AUROC for the top-20%
error per seed (mean over the four families), paired t over seeds, Holm over the six tasks.
Usage: python scripts/compare_report.py --preds C2r1 C3v3r1 --tag tune --seeds 0,1,2,3,4 [--vs base lin_bce] [--target oi]
       [--dump DIR] --out results/X.jsonl --name NAME"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from scipy import stats
from detect.meta import load, G3_LIST, unit_rank
from cfrisk_synth import auroc, naurc
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--vs", nargs="*", default=[])
ap.add_argument("--tag", required=True, help="prediction dir suffix, e.g. tune, check, final3"); ap.add_argument("--seeds", required=True)
ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot"); ap.add_argument("--target", default="rr", choices=["rr", "oi"])
ap.add_argument("--out", required=True); ap.add_argument("--name", default="")
ap.add_argument("--tasks", default="can,lift,liftpeg,pokecube,pullcube,square"); a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]; EVAL = a.tasks.split(","); rng = np.random.default_rng(0)
R = [d for d in load(a.dump) if d["task"] in EVAL and d["seed"] in SEEDS]
for d in R: d["e"] = d["e_oi"] if a.target == "oi" else d["e_rr"]
P = lambda p, d: np.load(f"/var/tmp/cfrisk/preds/{p}_{a.tag}/{d['task']}_s{d['seed']}_{d['family']}.npy")
def sc(d, k):
    if k == "meta": return sum(unit_rank(P(p, d)) for p in a.preds)
    if k.startswith("vs:"): return P(k[3:], d)
    if k == "rankavg": return sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"])
    return d["X"][:, d["names"].index(k)]
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj
VS = [f"vs:{v}" for v in a.vs]; K = ["meta"] + G3_LIST + VS; out = {}
for T in EVAL:
    te = [d for d in R if d["task"] == T]; seeds = sorted(set(d["seed"] for d in te))
    if not te: continue
    A = {k: {s: np.mean([auroc(sc(d, k), d["e"] >= np.quantile(d["e"], 0.8)) for d in te if d["seed"] == s]) for s in seeds} for k in K}
    N = {k: float(np.mean([naurc(sc(d, k), d["e"], rng) for d in te])) for k in K}
    mA = {k: float(np.mean(list(A[k].values()))) for k in K}; b = max(G3_LIST, key=lambda k: mA[k])
    o = dict(n_seeds=len(seeds), auroc=mA, naurc=N, best=b)
    for ref in ["best"] + VS:
        r = b if ref == "best" else ref; dif = [A["meta"][s] - A[r][s] for s in seeds]
        t = stats.ttest_1samp(dif, 0.0) if len(seeds) > 1 else None
        o[f"margin_{ref}"] = float(np.mean(dif)); o[f"p_{ref}"] = float(t.pvalue) if t is not None else 1.0
        o[f"n_seeds_pos_{ref}"] = int(sum(x > 0 for x in dif))
    o["naurc_pass"] = N["meta"] < min(N[k] for k in G3_LIST); out[T] = o
for ref in ["best"] + VS:
    adj = holm(np.array([out[T][f"p_{ref}"] for T in out]))   # Holm over the tasks present
    for T, q in zip(out, adj): out[T][f"p_holm_{ref}"] = float(q)
summ = {}
for ref in ["best"] + VS:
    m = [o[f"margin_{ref}"] for o in out.values()]
    summ[ref] = dict(mean_margin=float(np.mean(m)), n_ge_003=int(sum(x >= 0.03 for x in m)), n_ge_002=int(sum(x >= 0.02 for x in m)),
                     n_sig_pos=int(sum(o[f"p_holm_{ref}"] < 0.05 and o[f"margin_{ref}"] > 0 for o in out.values())),
                     n_sig_neg=int(sum(o[f"p_holm_{ref}"] < 0.05 and o[f"margin_{ref}"] < 0 for o in out.values())))
    print(f"{a.name or '+'.join(a.preds)} [{a.target}] vs {ref:14s} mean {summ[ref]['mean_margin']:+.4f} | >=0.03 {summ[ref]['n_ge_003']}/{len(out)} | "
          f"Holm+ {summ[ref]['n_sig_pos']}/{len(out)} Holm- {summ[ref]['n_sig_neg']}/{len(out)} | " + " ".join(f"{T[:5]} {o[f'margin_{ref}']:+.3f}" for T, o in out.items()))
print(f"  mean AUROC meta {np.mean([o['auroc']['meta'] for o in out.values()]):.3f}  oracle-best {np.mean([o['auroc'][o['best']] for o in out.values()]):.3f}"
      f"  ens_contrast {np.mean([o['auroc']['ens_contrast'] for o in out.values()]):.3f}  nAURC pass {sum(o['naurc_pass'] for o in out.values())}/6")
open(os.path.join(ROOT, a.out), "a").write(json.dumps(dict(exp="compare", name=a.name, preds=a.preds, vs=a.vs, tag=a.tag, seeds=SEEDS, dump=a.dump,
    target=a.target, per_task=out, summary=summ, **git_info())) + "\n")
