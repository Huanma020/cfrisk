"""Stage 0 of the redesign (alpha-beta transport): state-level quantities per (task, seed), in units of the training
increment std (per coordinate): surprise r = y_obs - mu(z,a); predicted action effect c_f = mu(z,a'_f) - mu(z,a);
target t_f = Y(a'_f) - mu(z,a) for the four families. Also what is needed to turn a state prediction into a gain.
Output /var/tmp/cfrisk/ab/<task>_s<seed>.npz (env CFRISK_AB)."""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split, QDIR, FAMS
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args(); assert a.seed < 20
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz")); te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb")); last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = D["nxt"][[last[dm] for dm in D["demo"][ev]]]; sdo = D["obs"][tr].std(0) + 1e-8; z, act, y = D["obs"][ev], D["act"][ev], D["nxt"][ev]
Pa = wm.all_std(z, act); mu_a = Pa.mean(0); active = (D["nxt"][tr] - D["obs"][tr]).std(0) > 1e-6
out = dict(r=((y - z - wm.mu_d) / wm.sd_d - mu_a).astype(np.float32), base=z + wm.mu_d + mu_a * wm.sd_d, y=y, goal=goal, sdo=sdo, sd_d=wm.sd_d, active=active, ens_a=Pa.std(0).astype(np.float32),
           t_idx=D["t"][ev], sigma=np.array([str(q) for q in D["quality"][ev]]))
for f in FAMS:
    Pb = wm.all_std(z, Q[f"{f}_ap"]); mu_b = Pb.mean(0)
    out[f"c_{f}"] = (mu_b - mu_a).astype(np.float32); out[f"t_{f}"] = ((Q[f"{f}_y_cf"] - z - wm.mu_d) / wm.sd_d - mu_a).astype(np.float32); out[f"ycf_{f}"] = Q[f"{f}_y_cf"]; out[f"ens_{f}"] = (Pb - Pa).std(0).astype(np.float32)
    out[f"adist_{f}"] = np.linalg.norm(Q[f"{f}_ap"] - act, axis=1).astype(np.float32)
dst = os.environ.get("CFRISK_AB", "/var/tmp/cfrisk/ab"); os.makedirs(dst, exist_ok=True); np.savez(f"{dst}/{a.task}_s{a.seed}.npz", **out); print(a.task, a.seed, "ok", int(active.sum()), "/", len(active))
