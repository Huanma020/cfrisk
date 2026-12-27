"""A50 (dev, path 2): decision-aware data with gain-specific factual features. Like scripts/dec_dump.py (target
|g^ - g|, progress cost c(s) = ||(s - goal)/sd_obs||), plus features computed from the ensemble members' gains:
  gh_abs, cost_obs (as before); ens_g_std (std over members of the member gains); g_tstat_abs = |g^| / ens_g_std;
  sign_dis (fraction of members whose gain sign differs from g^); goi_diff = |g^ - g^_OI| (gain under the model
  prediction T_O); cost_tr (predicted cost after a'); robs_proj (logged residual projected on the cost gradient).
Signed factual quantities gh, gh_oi, g_tstat are stored separately. Output /var/tmp/cfrisk/dump_dec2."""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split, QDIR, FAMS
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
if a.seed >= 20:
    import heldout_guard; heldout_guard.check(a.seed)
SRC = os.environ.get("CFRISK_DUMP_V3", "/var/tmp/cfrisk/dump_v3"); DST = os.environ.get("CFRISK_DUMP_DEC2", "/var/tmp/cfrisk/dump_dec2")
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]; from models.world_model import wm_suffix
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}{wm_suffix()}.pt", "rb"))   # suffix: world-model variant / actuation noise (empty by default)
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = D["nxt"][[last[dm] for dm in D["demo"][ev]]]; sdo = D["obs"][tr].std(0) + 1e-8
cost = lambda s: np.linalg.norm((s - goal) / sdo, axis=1)
z, act, y = D["obs"][ev], D["act"][ev], D["nxt"][ev]; Pa = wm.all_std(z, act); mu_a = Pa.mean(0); cy = cost(y)
grad = (y - goal) / sdo ** 2 / (cy[:, None] + 1e-9); robs_proj = np.abs((grad * (y - (z + wm.mu_d + mu_a * wm.sd_d))).sum(1))
os.makedirs(DST, exist_ok=True)
for f in FAMS:
    Pb = wm.all_std(z, Q[f"{f}_ap"]); mu_b = Pb.mean(0)
    TR = y + (mu_b - mu_a) * wm.sd_d; gh = cy - cost(TR); g = cy - cost(Q[f"{f}_y_cf"])
    gm = np.stack([cy - cost(y + (Pb[m] - Pa[m]) * wm.sd_d) for m in range(Pa.shape[0])]); gs = gm.std(0) + 1e-9
    gh_oi = cy - cost(z + wm.mu_d + mu_b * wm.sd_d)
    new = {"gh_abs": np.abs(gh) + 1e-9, "cost_obs": cy, "ens_g_std": gs, "g_tstat_abs": np.abs(gh) / gs + 1e-9,
           "sign_dis": (np.sign(gm) != np.sign(gh)[None]).mean(0), "goi_diff": np.abs(gh - gh_oi) + 1e-9, "cost_tr": cost(TR), "robs_proj": robs_proj + 1e-12}
    old = dict(np.load(f"{SRC}/{a.task}_s{a.seed}_{f}.npz"))
    old.update(feat_names=np.array([str(x) for x in old["feat_names"]] + list(new)), X=np.concatenate([old["X"]] + [v[:, None] for v in new.values()], 1),
               e_rr=np.abs(gh - g) + 1e-12, e_state=old["e_rr"], g=g, gh=gh, gh_oi=gh_oi, g_tstat=gh / gs)
    np.savez_compressed(f"{DST}/{a.task}_s{a.seed}_{f}.npz", **old)
print(a.task, a.seed, "ok")
