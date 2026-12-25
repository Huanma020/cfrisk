"""ASSUMPTIONS M8: per task x dev seed, retrain the (deterministic) world model exactly as robot_eval.py, save it, and
dump factual proxy events (features + proxy labels) from the TEST-split logged transitions.
Output: /var/tmp/cfrisk/dump_proxy/<task>_s<seed>.npz ; WM checkpoint /var/tmp/cfrisk/wm/<task>_s<seed>.pt"""
import argparse, json, os, pickle, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from data.queries import trans_path, split, QDIR
from models.world_model import WorldModel, fit_wm, wm_variant, wm_suffix
from features.factual import factual_features, FEATS, coord_features, FEATS_V3
from features.proxy import partners, proxy_label, proxy_label_corr, temporal_partners
from provenance import git_info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=20000); a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")); import heldout_guard; heldout_guard.check(a.seed)
    torch.manual_seed(a.seed); t0 = time.time()
    D = dict(np.load(trans_path(a.task, a.seed))); te = split(D, a.seed); tr = np.where(~te)[0]
    wpath = f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}{wm_suffix()}.pt"; os.makedirs(os.path.dirname(wpath), exist_ok=True)
    if os.path.exists(wpath): wm = pickle.load(open(wpath, "rb"))
    else:
        wm = fit_wm(a.seed, D["obs"][tr], D["act"][tr], D["nxt"][tr])
        pickle.dump(wm, open(wpath, "wb"))
    train_X = np.concatenate([D["obs"][tr], D["act"][tr]], 1); act_sd = D["act"][tr].std(0) + 1e-8
    T = np.where(te)[0]; rng = np.random.default_rng(3000 + a.seed)
    if os.environ.get("CFRISK_PROXY_MODE") == "temporal":      # A19 dev: same-demo time-shifted partners
        i, j, krank = temporal_partners(D["demo"], D["t"], rng, a.n, idx_pool=T)
        m, s_ = D["obs"][T].mean(0), D["obs"][T].std(0) + 1e-8
        dist = np.linalg.norm((D["obs"][i] - D["obs"][j]) / s_, axis=1)
    else:
        ai, aj, dist, krank = partners(D["obs"][T], D["demo"][T], rng, a.n)
        i, j = T[ai], T[aj]
    H = D["act"].shape[1] // 7; pi = np.maximum(i - H, 0); has_prev = (D["t"][i] >= H) & (D["demo"][pi] == D["demo"][i])
    z_prev = np.where(has_prev[:, None], D["obs"][pi], D["obs"][i])
    feats, _, _ = factual_features(wm, D["obs"][i], D["act"][i], D["nxt"][i], D["act"][j], D["contacts"][i], train_X, act_sd, z_prev=z_prev)
    e = proxy_label(wm, D["obs"][i], D["nxt"][i], D["act"][i], D["obs"][j], D["nxt"][j], D["act"][j])
    if os.environ.get("CFRISK_PROXY_V3"):              # v2 dev: append v3 per-coordinate features to proxy events
        cf = coord_features(wm, D["obs"][i], D["act"][i], D["nxt"][i], D["act"][j])
        feats.update(cf); NAMES = FEATS + FEATS_V3
    else: NAMES = FEATS
    e_corr = proxy_label_corr(wm, D["obs"][i], D["nxt"][i], D["act"][i], D["obs"][j], D["nxt"][j], D["act"][j])
    dt = np.abs(D["t"][i] - D["t"][j])
    mu_b = wm.all_std(D["obs"][i], D["act"][j]).mean(0)   # A31: proxy label for the model prediction T_O = mu(z_i, a_j)
    e_oi = ((wm.to_std(D["obs"][j], D["nxt"][j]) - mu_b) ** 2).sum(1)
    PXD = os.environ.get("CFRISK_PROXY_DUMP", "/var/tmp/cfrisk/dump_proxy"); os.makedirs(PXD, exist_ok=True)
    np.savez_compressed(f"{PXD}/{a.task}_s{a.seed}.npz", mech=a.task, seed=a.seed, family="proxy",
                        feat_names=np.array(NAMES), X=np.stack([feats[k] for k in NAMES], 1), e_rr=e, e_oi=e_oi, e_corr=e_corr, k_rank=krank, dt=dt, state_dist=dist)
    rec = dict(exp="proxy_dump", task=a.task, seed=a.seed, n=int(len(i)), mean_e=float(e.mean()), mean_e_corr=float(e_corr.mean()), med_state_dist=float(np.median(dist)),
               wall_s=time.time() - t0, gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, **git_info())
    open(os.path.join(ROOT, os.environ.get("CFRISK_PROXY_LOG", "results/proxy_dump.jsonl")), "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec))


if __name__ == "__main__":
    main()
