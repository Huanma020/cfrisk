"""A65 (dev baseline): target-only proxy calibration data. No twin outcome is used. On the target's own logged test
transitions, anchor i is paired with a neighbour j from another demonstration (features/proxy.partners); the neighbour's
action a_j plays the alternative action and its logged increment plays the twin outcome: y_px = z_i + (y_j - z_j).
Stored per (task, seed): gh, gh_oi, g_tstat of the world model for (z_i, a_i, y_i, a_j) and the proxy gain g_px.
Output /var/tmp/cfrisk/dump_pcal/<task>_s<seed>.npz. Development seeds only."""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from data.queries import trans_path, split
from features.proxy import partners
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n", type=int, default=20000); a = ap.parse_args()
assert a.seed <= 9, "development seeds only"
D = dict(np.load(trans_path(a.task, a.seed))); te = split(D, a.seed); tr = np.where(~te)[0]; T = np.where(te)[0]
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb")); rng = np.random.default_rng(7000 + a.seed)
ai, aj, dist, krank = partners(D["obs"][T], D["demo"][T], rng, a.n); i, j = T[ai], T[aj]
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = D["nxt"][[last[dm] for dm in D["demo"][i]]]; sdo = D["obs"][tr].std(0) + 1e-8; cost = lambda s: np.linalg.norm((s - goal) / sdo, axis=1)
z, act, y, ap_ = D["obs"][i], D["act"][i], D["nxt"][i], D["act"][j]; ypx = z + (D["nxt"][j] - D["obs"][j])
Pa, Pb = wm.all_std(z, act), wm.all_std(z, ap_); mu_a, mu_b = Pa.mean(0), Pb.mean(0); cy = cost(y)
gh = cy - cost(y + (mu_b - mu_a) * wm.sd_d); gm = np.stack([cy - cost(y + (Pb[m] - Pa[m]) * wm.sd_d) for m in range(Pa.shape[0])]); gs = gm.std(0) + 1e-9
goi = cy - cost(z + wm.mu_d + mu_b * wm.sd_d); os.makedirs("/var/tmp/cfrisk/dump_pcal", exist_ok=True)
np.savez_compressed(f"/var/tmp/cfrisk/dump_pcal/{a.task}_s{a.seed}.npz", gh=gh, gh_oi=goi, g_tstat=gh / gs, g_px=cy - cost(ypx), state_dist=dist)
print(a.task, a.seed, "ok", float(np.corrcoef(gh, cy - cost(ypx))[0, 1]))
