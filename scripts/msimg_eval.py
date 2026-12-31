"""A101: TwinPrior on the ManiSkill image population (second engine, image world models; data/systems_msimg.json).
  cross : prior and constants trained on all Meta-World image systems (development population), applied unchanged.
  within: leave-one-task-out inside ManiSkill (7 tasks).
  both  : Meta-World systems + the ManiSkill systems of the other tasks.
Spaces physd (readout) and feat; system-level medians as in the paper (SYSCTX=1). Development results (nothing sealed).
env SYSIMG (Meta-World dumps), MSIMG (ManiSkill dumps).  -> results/msimg_eval.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); DEV = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); MS = os.environ.get("MSIMG", "/var/tmp/cfrisk/msimg"); os.environ["SYSIMG"] = DEV; os.environ["SYSCTX"] = "1"
import sysimg_main as sm
K = ("oi", "rr", "a1_blearn", "alearn_b1", "gconst", "full", "oracle")
def tci(v, tasks, nb=2000):
    tk = sorted(set(tasks)); ix = {t: [j for j, x in enumerate(tasks) if x == t] for t in tk}; rs = np.random.default_rng(0); b = [np.median(v[np.concatenate([ix[tk[k]] for k in rs.choice(len(tk), len(tk))])]) for _ in range(nb)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for ver, ab in (("physd", "ab_physd"), ("feat", "ab_feat")):
    nd = sm.pop(DEV, "data/systems_img.json", ab); nm = sm.pop(MS, "data/systems_msimg.json", ab); dev = list(nd["ids"]); T = sorted(nm["ids"]); SP = nm["SP"]; tasks = [SP[i]["task"] for i in T]; R = {}
    F = sm.fit_all(nd, dev); R["cross"] = {i: nm["one"](i, F[:5]) for i in T}
    for name in ("within", "both"):
        R[name] = {}
        for t in sorted(set(tasks)):
            if name == "within": F = sm.fit_all(nm, [i for i in T if SP[i]["task"] != t]); R[name].update({i: nm["one"](i, F[:5]) for i in T if SP[i]["task"] == t})
            else:      # joint population: copy the ManiSkill sources into the Meta-World namespace
                src = [i for i in T if SP[i]["task"] != t]
                for i in src: nd["ALL"][i] = nm["ALL"][i]; nd["SP"][i] = SP[i]
                F = sm.fit_all(nd, dev + src); R[name].update({i: nm["one"](i, F[:5]) for i in T if SP[i]["task"] == t})
                for i in src: del nd["ALL"][i]
    for name, P in R.items():
        M = {k: np.array([P[i][k] for i in T]) for k in K}; d = M["full"] - M["rr"]; dc = M["full"] - M["gconst"]; den = M["oracle"] - M["rr"]; g = den > 0.01
        out = dict(exp="msimg_eval", version=ver, train=name, n=len(T), n_dev=len(dev), median={k: float(np.median(M[k])) for k in K}, above={k: int((M["full"] > M[k]).sum()) for k in K if k != "full"}, const_above_rr=int((M["gconst"] > M["rr"]).sum()),
                   prior_minus_rr=[float(np.median(d))] + tci(d, tasks), prior_minus_const=[float(np.median(dc))] + tci(dc, tasks), gap_closed=float(np.median(d[g] / den[g])),
                   by_H={str(h): dict(n=int(sum(SP[i]["H"] == h for i in T)), **{k: float(np.median([P[i][k] for i in T if SP[i]["H"] == h])) for k in ("oi", "rr", "gconst", "full", "oracle")}) for h in sorted({SP[i]["H"] for i in T})},
                   by_task={t: dict(**{k: float(np.median([P[i][k] for i in T if SP[i]["task"] == t])) for k in ("rr", "gconst", "full", "oracle")}, above_rr=int(sum(P[i]["full"] > P[i]["rr"] for i in T if SP[i]["task"] == t)), n=tasks.count(t)) for t in sorted(set(tasks))}, per_sys=P)
        open(os.path.join(ROOT, "results/msimg_eval.jsonl"), "a").write(json.dumps(out) + "\n"); m = out["median"]
        print(f"{ver:5s} {name:6s} n={len(T)} model {m['oi']:.3f} reuse {m['rr']:.3f} const {m['gconst']:.3f} b-only {m['a1_blearn']:.3f} a-only {m['alearn_b1']:.3f} prior {m['full']:.3f} best {m['oracle']:.3f} | above reuse {out['above']['rr']} const {out['above']['gconst']} | prior-reuse {out['prior_minus_rr'][0]:+.3f} [{out['prior_minus_rr'][1]:+.3f},{out['prior_minus_rr'][2]:+.3f}] gap {out['gap_closed']:.2f} | const>reuse {out['const_above_rr']}", flush=True)
