"""A12 item 3: recompute dumps with feature set v1/v2 + v3 (per-coordinate summaries) from the cached world models.
Checks the recomputed base features against the existing dump. Twin errors are copied from the existing dump.
Output: /var/tmp/cfrisk/dump_v3/<task>_s<seed>_<family>.npz"""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from data.queries import trans_path, split, QDIR, FAMS
from features.factual import factual_features, coord_features, FEATS, FEATS_V3
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
assert not (20 <= a.seed <= 29)
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb"))
train_X = np.concatenate([D["obs"][tr], D["act"][tr]], 1); act_sd = D["act"][tr].std(0) + 1e-8
z, act, y_obs, c_obs = D["obs"][ev], D["act"][ev], D["nxt"][ev], D["contacts"][ev]
H = D["act"].shape[1] // 7; pi = np.maximum(ev - H, 0); has_prev = (D["t"][ev] >= H) & (D["demo"][pi] == D["demo"][ev])
z_prev = np.where(has_prev[:, None], D["obs"][pi], z)
os.makedirs("/var/tmp/cfrisk/dump_v3", exist_ok=True); maxdiff = 0
for f in FAMS:
    old = dict(np.load(f"/var/tmp/cfrisk/dump_robot/{a.task}_s{a.seed}_{f}.npz"))
    feats, _, _ = factual_features(wm, z, act, y_obs, Q[f"{f}_ap"], c_obs, train_X, act_sd, z_prev=z_prev)
    X0 = np.stack([feats[k] for k in FEATS], 1)
    maxdiff = max(maxdiff, float(np.max(np.abs(np.log(np.maximum(X0, 1e-12)) - np.log(np.maximum(old["X"], 1e-12))))))
    cf = coord_features(wm, z, act, y_obs, Q[f"{f}_ap"])
    old.update(feat_names=np.array(FEATS + FEATS_V3), X=np.concatenate([old["X"], np.stack([cf[k] for k in FEATS_V3], 1)], 1))
    np.savez_compressed(f"/var/tmp/cfrisk/dump_v3/{a.task}_s{a.seed}_{f}.npz", **old)
print(f"{a.task} s{a.seed}: max |log diff| of recomputed base features vs dump = {maxdiff:.2e}")
