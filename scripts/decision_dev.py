"""A12 item 1: decision layer. Per query choose residual reuse (RR) or the model prediction (OI).
Switch classifier P(e_rr > e_oi) trained on the other evaluation tasks (LOTO, tune split); threshold either 0.5 (fixed)
or chosen by inner LOTO on the training tasks (grid). Metric per held-out task: mean over files of
mean(e_chosen) / mean(e_rr) (lower is better); always-OI and oracle min(e_rr, e_oi) for reference."""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
from detect.meta import load
from meta_dev import featurize, fit_predict, EVAL_TASKS
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="tune"); ap.add_argument("--cfg", default='{"loss":"bce"}'); a = ap.parse_args()
cfg = json.loads(a.cfg); seeds = range(0, 5) if a.split == "tune" else range(5, 10); t0 = time.time()
R = [d for d in load("/var/tmp/cfrisk/dump_robot") if d["seed"] in seeds and d["task"] in EVAL_TASKS]
GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def fitpred(tr, te, seed=0):
    X = np.concatenate([featurize(d, cfg) for d in tr]); g = np.concatenate([(d["e_rr"] > d["e_oi"]).astype(float) for d in tr])
    w = np.concatenate([np.abs(d["e_rr"] - d["e_oi"]) / d["e_rr"].mean() for d in tr]) if cfg.get("costw") else None
    if w is not None and cfg.get("costw") == "sqrt": w = np.sqrt(w)
    p = fit_predict(cfg, X, g, g, [featurize(d, cfg) for d in te], seed, wtr=w)
    return [1 / (1 + np.exp(-x)) for x in p]


def rel(files, probs, tau):
    out = []
    for d, p in zip(files, probs):
        ch = np.where(p > tau, d["e_oi"], d["e_rr"]); out.append(ch.mean() / d["e_rr"].mean())
    return float(np.mean(out))


per = {}
for T in EVAL_TASKS:
    trT = [t for t in EVAL_TASKS if t != T]
    inner = {tau: [] for tau in GRID}                        # inner LOTO for the threshold
    for V in trT:
        tr = [d for d in R if d["task"] in trT and d["task"] != V]; va = [d for d in R if d["task"] == V]
        pv = fitpred(tr, va)
        for tau in GRID: inner[tau].append(rel(va, pv, tau))
    tau_star = min(GRID, key=lambda t: np.mean(inner[t]))
    te = [d for d in R if d["task"] == T]; pt = fitpred([d for d in R if d["task"] in trT], te)
    per[T] = dict(tau=tau_star, switch_tau=rel(te, pt, tau_star), switch_05=rel(te, pt, 0.5),
                  always_oi=float(np.mean([d["e_oi"].mean() / d["e_rr"].mean() for d in te])),
                  oracle=float(np.mean([np.minimum(d["e_rr"], d["e_oi"]).mean() / d["e_rr"].mean() for d in te])),
                  by_family={d["family"]: None for d in te})
    for f in ["support", "local", "uniform", "flip"]:
        fs = [(d, p) for d, p in zip(te, pt) if d["family"] == f]
        per[T]["by_family"][f] = dict(switch=rel([x[0] for x in fs], [x[1] for x in fs], tau_star),
                                      always_oi=float(np.mean([d["e_oi"].mean() / d["e_rr"].mean() for d, _ in fs])))
    print(f"{T:9s} tau*={tau_star}  switch {per[T]['switch_tau']:.3f}  (tau .5: {per[T]['switch_05']:.3f})  always-OI {per[T]['always_oi']:.3f}  oracle {per[T]['oracle']:.3f}  | "
          + " ".join(f"{f[:4]} {v['switch']:.2f}/{v['always_oi']:.2f}" for f, v in per[T]["by_family"].items()), flush=True)
m = {k: float(np.mean([p[k] for p in per.values()])) for k in ["switch_tau", "switch_05", "always_oi", "oracle"]}
print("mean relative error (always-RR = 1):", {k: round(v, 3) for k, v in m.items()}, f"({time.time() - t0:.0f}s)")
open(os.path.join(ROOT, "results/decision_dev.jsonl"), "a").write(json.dumps(dict(exp="decision_dev", split=a.split, cfg=cfg, per_task=per, mean=m, **git_info())) + "\n")
