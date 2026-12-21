"""PROTOCOL_FINAL2 part C: decision-aware MetaCFR on held-out seeds 30-39 (evaluation only).
Reads dump_dec_final2 (g, g^ and features per query) and saved predictions DEC_final2, C2_final2, C3v3_final2.
(C1) selective OPE error |mean g^ - mean g| on the states kept, mean over keep fractions 0.5..1.0 (step 0.1), as in
     scripts/downstream.py; risk scores none, ens_contrast, gh_abs, MetaCFR-S, decision-aware MetaCFR, oracle.
(C2) AUROC for the top-20% decision errors |g^ - g| (secondary, reported): decision-aware MetaCFR vs the best of the
     PROTOCOL_G3 list plus gh_abs, per task, paired t over seeds with Holm over the six tasks."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from scipy import stats
from detect.meta import G3_LIST
from cfrisk_synth import auroc
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_dec_final2"); ap.add_argument("--tag", default="final2")
ap.add_argument("--seeds", default="30,31,32,33,34,35,36,37,38,39"); ap.add_argument("--out", default="results/final2.jsonl"); a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]; EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; FAMS = ["support", "local", "uniform", "flip"]
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)
QO = np.round(np.arange(0.5, 1.01, 0.1), 1); OPE = ["none", "ens_contrast", "gh_abs", "metacfr", "dec", "oracle"]; AU = G3_LIST + ["gh_abs"]
P = lambda m, T, s, f: np.load(f"/var/tmp/cfrisk/preds/{m}_{a.tag}/{T}_s{s}_{f}.npy")
res, pt, pb = {}, [], []
for T in EVAL:
    ope = {k: [] for k in OPE}; au = {k: {s: [] for s in SEEDS} for k in AU + ["dec"]}
    for s in SEEDS:
        for f in FAMS:
            z = np.load(f"{a.dump}/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]; X = z["X"]; g, gh = z["g"], z["gh"]
            e = np.abs(gh - g); y = e >= np.quantile(e, 0.8)
            col = lambda k: sum(rk(X[:, n.index(c)]) for c in ["ens_contrast", "contrast_norm", "ilo_coord"]) if k == "rankavg" else X[:, n.index(k)]
            R = {"none": None, "ens_contrast": rk(X[:, n.index("ens_contrast")]), "gh_abs": rk(X[:, n.index("gh_abs")]),
                 "metacfr": rk(rk(P("C2", T, s, f)) + rk(P("C3v3", T, s, f))), "dec": rk(P("DEC", T, s, f)), "oracle": rk(e)}
            for k in OPE:
                ope[k].append(np.mean([abs(gh.mean() - g.mean()) if R[k] is None else abs(gh[R[k] <= q].mean() - g[R[k] <= q].mean()) for q in QO]))
            for k in AU: au[k][s].append(auroc(col(k), y))
            au["dec"][s].append(auroc(P("DEC", T, s, f), y))
    A = {k: np.array([np.mean(au[k][s]) for s in SEEDS]) for k in au}
    best = max(AU, key=lambda k: A[k].mean()); d = A["dec"] - A[best]; t, p = stats.ttest_rel(A["dec"], A[best])
    res[T] = dict(ope={k: float(np.mean(v)) for k, v in ope.items()}, auroc={k: float(A[k].mean()) for k in A}, best=best,
                  margin=float(d.mean()), t=float(t), p=float(p)); pt.append(p); pb.append(T)
order = np.argsort(pt); m = len(pt); adj = np.zeros(m); run = 0
for r, i in enumerate(order): run = max(run, min(1.0, (m - r) * pt[i])); adj[i] = run
for i, T in enumerate(pb): res[T]["p_holm"] = float(adj[i])
mo = {k: float(np.mean([res[T]["ope"][k] for T in EVAL])) for k in OPE}
n_lower = int(sum(res[T]["ope"]["dec"] < res[T]["ope"]["ens_contrast"] for T in EVAL))
c1 = mo["dec"] < mo["ens_contrast"] and mo["dec"] < mo["gh_abs"] and n_lower >= 4
print("(C1) selective OPE error, mean over tasks: " + "  ".join(f"{k} {v:.3f}" for k, v in mo.items()))
for T in EVAL: print(f"  {T:9s} " + "  ".join(f"{k} {res[T]['ope'][k]:.3f}" for k in OPE))
print(f"  decision-aware lower than ens_contrast on {n_lower}/6 -> C1 {'PASS' if c1 else 'FAIL'}")
print("(C2) decision-error AUROC, decision-aware vs best single (reported):")
for T in EVAL: print(f"  {T:9s} dec {res[T]['auroc']['dec']:.3f}  best {res[T]['best']} {res[T]['auroc'][res[T]['best']]:.3f}  margin {res[T]['margin']:+.3f}  p_holm {res[T]['p_holm']:.2g}")
open(os.path.join(ROOT, a.out), "a").write(json.dumps(dict(exp="final2_dec", per_task=res, ope_mean=mo, n_lower_vs_ens=n_lower, c1_pass=bool(c1), **git_info())) + "\n")
