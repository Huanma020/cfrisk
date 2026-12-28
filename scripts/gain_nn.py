"""A64 (dev baseline): matching estimator of the counterfactual gain, without a world model. For a query (z, a') take
the k nearest training transitions in standardised (state, action) space and transfer their logged increments:
y_nn = z + mean_k(nxt_j - obs_j), g_nn = c(y_obs) - c(y_nn). k = 1 and 5. Output aligned with dump_dec2 files:
/var/tmp/cfrisk/dump_nn/<task>_s<seed>_<family>.npz (g_nn1, g_nn5, d_nn = distance to the nearest neighbour)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, torch
from data.queries import trans_path, split, QDIR, FAMS
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
assert a.seed <= 9, "development seeds only"
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz")); te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = D["nxt"][[last[dm] for dm in D["demo"][ev]]]; sdo = D["obs"][tr].std(0) + 1e-8; cost = lambda s: np.linalg.norm((s - goal) / sdo, axis=1)
z, y = D["obs"][ev], D["nxt"][ev]; X = np.concatenate([D["obs"][tr], D["act"][tr]], 1); mu, sd = X.mean(0), X.std(0) + 1e-8; inc = D["nxt"][tr] - D["obs"][tr]
dev = "cuda"; Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev); os.makedirs("/var/tmp/cfrisk/dump_nn", exist_ok=True)
for f in FAMS:
    q = torch.tensor((np.concatenate([z, Q[f"{f}_ap"]], 1) - mu) / sd, dtype=torch.float32, device=dev); idx = []; dn = []
    for b in range(0, len(q), 1024):
        v, ix = torch.cdist(q[b:b + 1024], Xt).topk(5, largest=False); idx.append(ix.cpu().numpy()); dn.append(v[:, 0].cpu().numpy())
    idx = np.concatenate(idx); g1 = cost(y) - cost(z + inc[idx[:, 0]]); g5 = cost(y) - cost(z + inc[idx].mean(1))
    np.savez_compressed(f"/var/tmp/cfrisk/dump_nn/{a.task}_s{a.seed}_{f}.npz", g_nn1=g1, g_nn5=g5, d_nn=np.concatenate(dn))
print(a.task, a.seed, "ok")
