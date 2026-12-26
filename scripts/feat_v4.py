"""A48: v4 features = factual surrogates of the interaction term. The interaction is the variance of the outcome
difference over the hidden disturbance; we measure how much the model's predicted action effect
c(z) = mu(z, a') - mu(z, a) changes when the observed state is perturbed (Gaussian, at fractions of the one-chunk
increment scale) or replaced by the previous logged state. Reads dump_v3, writes dump_v4 (same files + v4 columns)."""
import argparse, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from data.queries import trans_path, split, QDIR, FAMS
from models.world_model import wm_suffix
FEATS_V4 = ["csens_01", "csens_05", "csens_05_max", "csens_prev", "csens_prev_max", "csens_rel"]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    import heldout_guard; heldout_guard.check(a.seed)
    D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
    te = split(D, a.seed); tr = np.where(~te)[0]; ev = Q["ev"]
    wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}{wm_suffix()}.pt", "rb"))
    z, act = D["obs"][ev], D["act"][ev]; sd_inc = (D["nxt"][tr] - D["obs"][tr]).std(0)
    H = D["act"].shape[1] // 7; pi = np.maximum(ev - H, 0); has_prev = (D["t"][ev] >= H) & (D["demo"][pi] == D["demo"][ev])
    z_prev = np.where(has_prev[:, None], D["obs"][pi], z)
    SRC = os.environ.get("CFRISK_DUMP_V3", "/var/tmp/cfrisk/dump_v3"); DST = os.environ.get("CFRISK_DUMP_V4", "/var/tmp/cfrisk/dump_v4"); os.makedirs(DST, exist_ok=True)
    rng = np.random.default_rng(7000 + a.seed); K = 8
    con = lambda zz, ap_: (wm.all_std(zz, ap_) - wm.all_std(zz, act)).mean(0)          # predicted action effect, standardised, [N, d]
    for f in FAMS:
        old = dict(np.load(f"{SRC}/{a.task}_s{a.seed}_{f}.npz")); ap_ = Q[f"{f}_ap"]; c0 = con(z, ap_); out = {}
        for al, nm in ((0.1, "csens_01"), (0.5, "csens_05")):
            C = np.stack([con(z + al * sd_inc * rng.standard_normal(z.shape).astype(z.dtype), ap_) for _ in range(K)]); v = C.var(0)
            out[nm] = v.sum(1)
            if nm == "csens_05": out["csens_05_max"] = v.max(1)
        dp = (con(z_prev, ap_) - c0) ** 2; out["csens_prev"] = dp.sum(1); out["csens_prev_max"] = dp.max(1)
        out["csens_rel"] = out["csens_05"] / np.maximum((c0 ** 2).sum(1), 1e-12)          # sensitivity relative to the effect size
        old.update(feat_names=np.array([str(n) for n in old["feat_names"]] + FEATS_V4), X=np.concatenate([old["X"], np.stack([np.maximum(out[k], 1e-12) for k in FEATS_V4], 1)], 1))
        np.savez_compressed(f"{DST}/{a.task}_s{a.seed}_{f}.npz", **old)
    print(f"{a.task} s{a.seed} v4 done", flush=True)
