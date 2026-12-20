"""A23 (dev): learned adoption rule. Classifier P(true gain g > 0) from factual features + the predicted gain g^
(as rank features of g^+ and g^-), trained on the OTHER evaluation tasks' twin outcomes (LOTO, tune split).
Adopt iff P > tau. Compared with the margin rule g^ > kappa at matched harmful-adoption budgets; both rules get a
100-point threshold sweep. Optionally a combined rule: g^ > kappa AND P > tau (2-D)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
from detect.meta import load, unit_rank
from meta_dev import fit_predict, V1
from features.factual import FEATS_V3
from provenance import git_info
EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; BUD = [0.02, 0.04, 0.06]
cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"loss": "bce"}
R = [d for d in load("/var/tmp/cfrisk/dump_dec") if d["task"] in EVAL and d["seed"] <= 4]
for d in R:
    z = np.load(f"/var/tmp/cfrisk/dump_dec/{d['task']}_s{d['seed']}_{d['family']}.npz"); d["g"], d["gh"] = z["g"], z["gh"]
    d["F"] = np.concatenate([d["X"][:, [d["names"].index(k) for k in V1 + FEATS_V3 + ["gh_abs", "cost_obs"]]],
                             unit_rank(np.maximum(d["gh"], 0))[:, None], unit_rank(np.maximum(-d["gh"], 0))[:, None], (d["gh"] > 0)[:, None].astype(float)], 1)
out = {}
for T in EVAL:
    tr = [d for d in R if d["task"] != T]; te = [d for d in R if d["task"] == T]
    X = np.concatenate([d["F"] for d in tr]); yb = np.concatenate([(d["g"] > 0).astype(float) for d in tr])
    P = fit_predict(cfg, X, yb, yb, [d["F"] for d in te], seed=0)
    acc = {}
    for d, p in zip(te, P):
        g, gh = d["g"], d["gh"]
        pk = [(np.mean((gh > k) * (g < 0)), np.mean((gh > k) * g)) for k in np.quantile(gh, np.linspace(0, 0.995, 100))]
        pc = [(np.mean((p > t) * (g < 0)), np.mean((p > t) * g)) for t in np.quantile(p, np.linspace(0, 0.995, 100))]
        p2 = [(np.mean((gh > k) * (p > t) * (g < 0)), np.mean((gh > k) * (p > t) * g)) for k in np.quantile(gh, np.linspace(0, 0.99, 10)) for t in np.quantile(p, np.linspace(0, 0.99, 10))]
        for name, pts in [("kappa", pk), ("clf", pc), ("kappa+clf", p2)]:
            for B in BUD: acc.setdefault(f"{name}@{B}", []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]))
        acc.setdefault("best", []).append(np.mean(np.maximum(g, 0)))
    out[T] = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"{T:9s} " + "  ".join(f"{k} {v:.4f}" for k, v in out[T].items() if "@0.02" in k) + f"  best {out[T]['best']:.3f}", flush=True)
for B in BUD: print(f"mean @harm<={B}: " + "  ".join(f"{n} {np.mean([out[T][f'{n}@{B}'] for T in EVAL]):.4f}" for n in ["kappa", "clf", "kappa+clf"]))
open(os.path.join(ROOT, "results/downstream.jsonl"), "a").write(json.dumps(dict(exp="gain_clf", cfg=cfg, res=out, **git_info())) + "\n")
