"""A44: why do proxy events work? For each task (dev seeds), AUROC of every single factual score for the top-20% of
(i) the twin error, (ii) the temporal proxy label, (iii) the proxy label within state-distance quintiles (the nuisance
the zero-label members receive as an input). Reports the agreement between (i) and (ii)/(iii) across scores and tasks.
Appends one line to results/proxy_mechanism.jsonl."""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from scipy.stats import spearmanr
from provenance import git_info
V = "/var/tmp/cfrisk"; TASKS = ["lift", "can", "square", "pullcube", "pokecube", "liftpeg"]; FAMS = ["support", "local", "uniform", "flip"]
S = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord"]; seeds = range(0, 10)


def auroc(s, y):
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0; n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


t0 = time.time(); out = {}
for T in TASKS:
    tw = {k: [] for k in S}; px = {m: {k: [] for k in S} for m in ("temp", "temp_strat", "nbr", "nbr_strat")}; rho_d = {"temp": [], "nbr": []}
    for s in seeds:
        for f in FAMS:
            z = np.load(f"{V}/dump_robot/{T}_s{s}_{f}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]; top = z["e_rr"] >= np.quantile(z["e_rr"], 0.8)
            for k in S: tw[k].append(auroc(z["X"][:, n.index(k)], top))
        for m, d in (("temp", "dump_proxy_temp"), ("nbr", "dump_proxy")):
            z = np.load(f"{V}/{d}/{T}_s{s}.npz", allow_pickle=True); n = [str(x) for x in z["feat_names"]]; e = z["e_rr"]; sd = z["state_dist"]
            rho_d[m].append(spearmanr(e, sd)[0]); top = e >= np.quantile(e, 0.8)
            q = np.digitize(sd, np.quantile(sd, [0.2, 0.4, 0.6, 0.8]))
            for k in S:
                x = z["X"][:, n.index(k)]; px[m][k].append(auroc(x, top))
                a = []
                for b in range(5):
                    i = q == b; tb = e[i] >= np.quantile(e[i], 0.8); a.append(auroc(x[i], tb))
                px[m + "_strat"][k].append(np.mean(a))
    tw = np.array([np.mean(tw[k]) for k in S]); o = dict(twin=dict(zip(S, tw.round(4).tolist())), rho_label_statedist={m: float(np.mean(v)) for m, v in rho_d.items()})
    for m in px:
        v = np.array([np.mean(px[m][k]) for k in S]); o[m] = dict(auroc=dict(zip(S, v.round(4).tolist())), spearman_with_twin=float(spearmanr(v, tw)[0]),
                                                                  same_best=bool(S[int(v.argmax())] == S[int(tw.argmax())]), mean_abs_diff=float(np.abs(v - tw).mean()))
    out[T] = o
    print(T, "rho(label,state dist) temp %.2f nbr %.2f | spearman with twin: " % (o["rho_label_statedist"]["temp"], o["rho_label_statedist"]["nbr"])
          + "  ".join(f"{m} {o[m]['spearman_with_twin']:+.2f}" for m in px) + " | best twin " + S[int(tw.argmax())] + " best temp_strat " + max(o["temp_strat"]["auroc"], key=o["temp_strat"]["auroc"].get), flush=True)
open(os.path.join(ROOT, "results", "proxy_mechanism.jsonl"), "a").write(json.dumps(dict(exp="proxy_mechanism", seeds=list(seeds), res=out, wall_s=time.time() - t0, **git_info())) + "\n")
