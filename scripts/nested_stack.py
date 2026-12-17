"""A17 (dev): nested stacking weights. For held-out T, each member is trained (a) on all non-T eval tasks -> predicts T,
(b) for every V != T, on the eval tasks except {T, V} -> predicts V. Simplex weights (grid, step 0.1) maximise the mean
AUROC (top-20%) over the V's; the T prediction is the weighted rank average. T's labels are never used for T's weights."""
import argparse, itertools, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
from detect.meta import load, unit_rank, G3_LIST
from meta_dev import featurize, fit_predict, proxy_view, EVAL_TASKS
from cfrisk_synth import auroc, naurc
from provenance import git_info
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True, help='JSON {name: [dump_dir, proxy_dir, cfg]}'); ap.add_argument("--split", default="tune")
a = ap.parse_args(); M = json.loads(a.members); seeds = range(0, 5) if a.split == "tune" else range(5, 10); t0 = time.time()
DATA = {}
for name, (dump, pdir, cfg) in M.items():
    if dump in DATA: continue
    R = [d for d in load(dump) if d["seed"] in seeds and d["task"] in EVAL_TASKS]
    for d in R:
        z = np.load(f"{dump}/{d['task']}_s{d['seed']}_{d['family']}.npz"); d["ctx_raw"] = np.log(np.maximum(z["X"], 1e-12)).mean(0)
    C = np.stack([d["ctx_raw"] for d in R]); mu, sd = C.mean(0), C.std(0) + 1e-8
    for d in R: d["ctx"] = (d["ctx_raw"] - mu) / sd
    PX = [d for d in load(pdir) if d["seed"] in seeds and d["task"] in EVAL_TASKS] if pdir else []
    for d in PX:
        z = np.load(f"{pdir}/{d['task']}_s{d['seed']}.npz"); d["nuis"] = z["state_dist"] / np.median(z["state_dist"])
        d["ctx"] = np.mean([r["ctx"] for r in R if r["task"] == d["task"] and r["seed"] == d["seed"]], 0)
    DATA[dump] = (R, PX)


def predict(name, train_tasks, target):
    dump, pdir, cfg = M[name]; R, PX = DATA[dump]
    tr = [d for d in R if d["task"] in train_tasks]; te = [d for d in R if d["task"] == target]
    if cfg.get("proxy"):
        PXs = [proxy_view(d, cfg) for d in PX if d["task"] == target]
        rep = max(1, int(round(cfg.get("w_proxy", 1.0) * sum(len(d["y"]) for d in tr) / sum(len(d["y"]) for d in PXs))))
        tr = tr + PXs * rep
    X = np.concatenate([featurize(d, cfg) for d in tr]); y = np.concatenate([d["y"] for d in tr])
    g = np.concatenate([(d["e_rr"] >= np.quantile(d["e_rr"], 0.8)).astype(float) for d in tr])
    P = fit_predict(cfg, X, y, g, [featurize(d, cfg) for d in te], seed=0)
    return {(d["task"], d["seed"], d["family"]): unit_rank(p) for d, p in zip(te, P)}


names = list(M); K = len(names)
W = [np.array(w) / 10 for w in itertools.product(range(11), repeat=K) if sum(w) == 10]
ref = DATA[M[names[0]][0]][0]; rng = np.random.default_rng(0); per = {}
for T in EVAL_TASKS:
    trT = [t for t in EVAL_TASKS if t != T]
    score = np.zeros(len(W))
    for V in trT:
        pv = {n: predict(n, [t for t in trT if t != V], V) for n in names}
        files = [d for d in ref if d["task"] == V]
        for wi, w in enumerate(W):
            score[wi] += np.mean([auroc(sum(wk * pv[n][(d["task"], d["seed"], d["family"])] for wk, n in zip(w, names)), d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for d in files])
    w = W[int(np.argmax(score))]
    pt = {n: predict(n, trT, T) for n in names}; files = [d for d in ref if d["task"] == T]
    S = [sum(wk * pt[n][(d["task"], d["seed"], d["family"])] for wk, n in zip(w, names)) for d in files]
    S_eq = [sum(pt[n][(d["task"], d["seed"], d["family"])] for n in names) for d in files]
    au = lambda SS: float(np.mean([auroc(s, d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for s, d in zip(SS, files)]))
    A = {k: float(np.mean([auroc(d["X"][:, d["names"].index(k)] if k != "rankavg" else sum(d["X"][:, d["names"].index(f)] for f in ["ens_contrast", "contrast_norm", "ilo_coord"]), d["e_rr"] >= np.quantile(d["e_rr"], 0.8)) for d in files])) for k in G3_LIST}
    b = max(A, key=A.get)
    per[T] = dict(w=dict(zip(names, w.tolist())), nested=au(S) - A[b], equal=au(S_eq) - A[b], best=b)
    print(f"{T:9s} w={dict(zip(names, np.round(w, 1).tolist()))}  nested {per[T]['nested']:+.3f}  equal {per[T]['equal']:+.3f}", flush=True)
mn = {k: float(np.mean([p[k] for p in per.values()])) for k in ["nested", "equal"]}
print("mean margin:", {k: round(v, 4) for k, v in mn.items()}, " >=0.03:", {k: sum(p[k] >= 0.03 for p in per.values()) for k in ["nested", "equal"]}, f"({time.time() - t0:.0f}s)")
open(os.path.join(ROOT, "results/meta_dev.jsonl"), "a").write(json.dumps(dict(exp="nested_stack", split=a.split, members=M, per_task=per, mean=mn, **git_info())) + "\n")
