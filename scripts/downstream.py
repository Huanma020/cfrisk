"""Downstream use of the risk score (evaluation script; uses twin outcomes only to SCORE decisions).

Progress cost: c(s) = || (s - goal) / sd_obs ||, goal = last logged state of the same demo, sd_obs from the training split.
For each event and candidate family (alternative chunk a'):
  true gain  g   = c(y_obs) - c(Y(a'))           (switching from the logged chunk a to a')
  predicted  g^  = c(y_obs) - c(T_R),  T_R = y_obs + mu(z,a') - mu(z,a)  (residual reuse, raw units)
(1) Safe counterfactual improvement: adopt a' iff g^ > 0 and the risk rank (within the query set) <= q.
    Per q: realized gain = mean(adopt * g) over all states, adoption rate, harmful adoptions (adopt and g < 0).
    Threshold-free summary: mean realized gain over q in {0.1,...,1.0} (area under the gain-coverage curve).
(2) Selective OPE: estimate the policy value V = mean(g) over the states kept after dropping the riskiest (1 - q);
    error |mean(g^) - mean(g)| on the kept set, averaged over q in {0.5,...,1.0}.
Risk scores: none, act_dist, ens_contrast, robs, rankavg, MetaCFR-S (rank average of saved C2 and C3v3 predictions),
oracle e_rr (upper bound)."""
import argparse, json, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split, QDIR, FAMS
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); ap.add_argument("--dump", default="/var/tmp/cfrisk/dump_robot")
ap.add_argument("--pred_tag", default=""); ap.add_argument("--dec_preds", default=""); ap.add_argument("--out", default="results/downstream.jsonl"); a = ap.parse_args()
SEEDS = {"tune": range(0, 5), "check": range(5, 10), "final": range(20, 30)}[a.split]; tag = a.pred_tag or a.split
EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]
rk = lambda x: np.argsort(np.argsort(x)) / max(len(x) - 1, 1)
BUD = [0.02, 0.04, 0.06]; QS = np.round(np.arange(0.1, 1.01, 0.1), 1); QO = np.round(np.arange(0.5, 1.01, 0.1), 1)
SC = ["none", "act_dist", "ens_contrast", "robs", "rankavg", "metacfr", "gh_abs", "metacfr_dec", "oracle", "oracle_dec"]
res = {}
for T in EVAL:
    acc = {s: {"auc_gain": [], "harm": [], "ope": []} for s in SC}; base = {"adopt_all_gain": [], "best_gain": []}
    for seed in SEEDS:
        D = dict(np.load(trans_path(T, seed))); Q = dict(np.load(f"{QDIR}/{T}/seed{seed}/q.npz"))
        te = split(D, seed); tr = np.where(~te)[0]; ev = Q["ev"]
        wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{T}_s{seed}.pt", "rb"))
        last = {}
        for k, dm in enumerate(D["demo"]): last[dm] = k
        goal = D["nxt"][[last[dm] for dm in D["demo"][ev]]]; sdo = D["obs"][tr].std(0) + 1e-8
        cost = lambda s: np.linalg.norm((s - goal) / sdo, axis=1)
        z, act, y = D["obs"][ev], D["act"][ev], D["nxt"][ev]; mu_a = wm.all_std(z, act).mean(0)
        for f in FAMS:
            mu_b = wm.all_std(z, Q[f"{f}_ap"]).mean(0); TR = y + (mu_b - mu_a) * wm.sd_d
            g = cost(y) - cost(Q[f"{f}_y_cf"]); gh = cost(y) - cost(TR)
            dmp = np.load(f"{a.dump}/{T}_s{seed}_{f}.npz"); n = [str(x) for x in dmp["feat_names"]]; X = dmp["X"]; e = dmp["e_rr"]
            risk = {"none": np.zeros(len(g)), "act_dist": rk(X[:, n.index("act_dist")]), "ens_contrast": rk(X[:, n.index("ens_contrast")]),
                    "robs": rk(X[:, n.index("robs")]), "rankavg": rk(sum(rk(X[:, n.index(k)]) for k in ["ens_contrast", "contrast_norm", "ilo_coord"])),
                    "metacfr": rk(sum(rk(np.load(f"/var/tmp/cfrisk/preds/{m}_{tag}/{T}_s{seed}_{f}.npy")) for m in ["C2", "C3v3"])), "oracle": rk(e), "oracle_dec": rk(np.abs(gh - g)), "gh_abs": rk(np.abs(gh)),
                    "metacfr_dec": rk(np.load(f"/var/tmp/cfrisk/preds/{a.dec_preds}_{tag}/{T}_s{seed}_{f}.npy")) if a.dec_preds else np.zeros(len(g))}
            base["adopt_all_gain"].append(np.mean((gh > 0) * g)); base["best_gain"].append(np.mean(np.maximum(g, 0)))
            # harm-constrained gain (A22): operating points from a fine threshold sweep; max realized gain with harm <= B
            for s in SC + ["kappa"]:
                if s == "kappa":
                    pts = [(np.mean((gh > k) * (g < 0)), np.mean((gh > k) * g)) for k in np.quantile(gh, np.linspace(0, 0.995, 100))]
                elif s == "none": continue
                else:                                            # 2-D sweep: margin kappa on g^ AND risk rank <= q
                    r = risk[s]; pts = [(np.mean((gh > k) * (r <= q) * (g < 0)), np.mean((gh > k) * (r <= q) * g))
                                        for k in np.quantile(gh, np.linspace(0, 0.99, 34)) for q in np.linspace(0.05, 1, 20)]
                for B in BUD:
                    acc.setdefault(s, {}).setdefault(f"gain@harm<={B}", []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]))
            for s in SC:
                r = risk[s]
                gains = [np.mean((gh > 0) * (r <= q) * g) if s != "none" else np.mean((gh > 0) * g) for q in QS]
                harm = [np.mean((gh > 0) * (r <= q) * (g < 0)) if s != "none" else np.mean((gh > 0) * (g < 0)) for q in QS]
                ope = [abs(gh[r <= q].mean() - g[r <= q].mean()) if s != "none" else abs(gh.mean() - g.mean()) for q in QO]
                acc[s]["auc_gain"].append(np.mean(gains)); acc[s]["harm"].append(np.mean(harm)); acc[s]["ope"].append(np.mean(ope))
    res[T] = {s: {k: float(np.mean(v)) for k, v in acc[s].items()} for s in acc}
    res[T]["_base"] = {k: float(np.mean(v)) for k, v in base.items()}
print("(1) safe improvement: area under realized-gain curve (higher better) | harmful-adoption rate (lower better)")
print("task      " + " ".join(f"{s:>13s}" for s in SC))
for T in EVAL: print(f"{T:9s} " + " ".join(f"{res[T][s]['auc_gain']:+.3f}/{res[T][s]['harm']:.3f}" for s in SC) + f"   best possible {res[T]['_base']['best_gain']:.3f}")
print("mean      " + " ".join(f"{np.mean([res[T][s]['auc_gain'] for T in EVAL]):+.3f}/{np.mean([res[T][s]['harm'] for T in EVAL]):.3f}" for s in SC))
print("(2) selective OPE: |value error| on kept states, mean over keep-fraction 0.5..1.0 (lower better)")
for T in EVAL: print(f"{T:9s} " + " ".join(f"{res[T][s]['ope']:13.3f}" for s in SC))
print("mean      " + " ".join(f"{np.mean([res[T][s]['ope'] for T in EVAL]):13.3f}" for s in SC))
open(os.path.join(ROOT, a.out), "a").write(json.dumps(dict(exp="downstream", split=a.split, res=res, **git_info())) + "\n")

print("(3) harm-constrained gain: max realized gain with harmful-adoption rate <= B (higher better)")
H = ["kappa"] + [s for s in SC if s != "none"]
print("B      " + " ".join(f"{s:>12s}" for s in H))
for B in BUD: print(f"{B:<6} " + " ".join(f"{np.mean([res[T][s][f'gain@harm<={B}'] for T in EVAL]):12.4f}" for s in H))
