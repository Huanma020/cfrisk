"""A16 (dev only): train an auxiliary E=5 ensemble (seed + 500, same training split, same schedule as the WM ensemble
head) and append FEATS_AUX to the v3 dumps. Output /var/tmp/cfrisk/dump_aux/<task>_s<seed>_<family>.npz (dev seeds)."""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from data.queries import trans_path, split, QDIR, FAMS
from features.factual import aux_features, FEATS_AUX
from torch_models import MLPRegs
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
assert a.seed < 20
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb"))
apath = f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}_aux.pt"
if os.path.exists(apath): aux = pickle.load(open(apath, "rb"))
else:
    X = np.concatenate([D["obs"][tr], D["act"][tr]], 1); T = (D["nxt"][tr] - D["obs"][tr] - wm.mu_d) / wm.sd_d
    r = np.random.default_rng(a.seed + 500); idx = [r.integers(0, len(X), len(X)) for _ in range(5)]
    aux = MLPRegs(seed=(a.seed + 500) * 1000, **wm.kw).fit(X, T, idx); pickle.dump(aux, open(apath, "wb"))
os.makedirs("/var/tmp/cfrisk/dump_aux", exist_ok=True)
z, act = D["obs"][ev], D["act"][ev]
for f in FAMS:
    old = dict(np.load(f"/var/tmp/cfrisk/dump_v3/{a.task}_s{a.seed}_{f}.npz"))
    af = aux_features(wm, aux, z, act, Q[f"{f}_ap"])
    old.update(feat_names=np.array([str(x) for x in old["feat_names"]] + FEATS_AUX), X=np.concatenate([old["X"], np.stack([af[k] for k in FEATS_AUX], 1)], 1))
    np.savez_compressed(f"/var/tmp/cfrisk/dump_aux/{a.task}_s{a.seed}_{f}.npz", **old)
print(a.task, a.seed, "ok")
