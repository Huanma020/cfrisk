"""Decision-aware MetaCFR data (dev): copy the v3 dump, replace the target by the decision error |g^ - g| (progress-gain
error, see scripts/downstream.py) and append two factual features: |g^| (predicted gain magnitude) and c(y_obs)
(current distance to the demo's final logged state). Labels use twin outcomes (training tasks only see them through
the dump, as for e_rr). Output /var/tmp/cfrisk/dump_dec/<task>_s<seed>_<family>.npz"""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split, QDIR, FAMS
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
if a.seed >= 20:                                    # held-out seeds only through the guard (PROTOCOL_FINAL2)
    import heldout_guard; heldout_guard.check(a.seed)
SRC = os.environ.get("CFRISK_DUMP_V3", "/var/tmp/cfrisk/dump_v3"); DST = os.environ.get("CFRISK_DUMP_DEC", "/var/tmp/cfrisk/dump_dec")
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]; wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb"))
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = D["nxt"][[last[dm] for dm in D["demo"][ev]]]; sdo = D["obs"][tr].std(0) + 1e-8
cost = lambda s: np.linalg.norm((s - goal) / sdo, axis=1)
z, act, y = D["obs"][ev], D["act"][ev], D["nxt"][ev]; mu_a = wm.all_std(z, act).mean(0)
os.makedirs(DST, exist_ok=True)
for f in FAMS:
    TR = y + (wm.all_std(z, Q[f"{f}_ap"]).mean(0) - mu_a) * wm.sd_d
    gh = cost(y) - cost(TR); g = cost(y) - cost(Q[f"{f}_y_cf"])
    old = dict(np.load(f"{SRC}/{a.task}_s{a.seed}_{f}.npz"))
    old.update(feat_names=np.array([str(x) for x in old["feat_names"]] + ["gh_abs", "cost_obs"]),
               X=np.concatenate([old["X"], np.abs(gh)[:, None] + 1e-9, cost(y)[:, None]], 1),
               e_rr=np.abs(gh - g) + 1e-12, e_state=old["e_rr"], g=g, gh=gh)
    np.savez_compressed(f"{DST}/{a.task}_s{a.seed}_{f}.npz", **old)
print(a.task, a.seed, "ok")
