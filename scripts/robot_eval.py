"""Robot task x dev seed: world model -> factual features -> exact twin errors -> G2 metrics + per-score detection.

Frozen world-model schedule (scripts/wm_schedule.py on can seed 0, results/wm_schedule.jsonl): 20k steps, batch 512,
lr 3e-3, cosine, E=5, 3x512 SiLU. G2 definitions: PROTOCOL_G2.md (pooled over the four families, per seed).
Writes one line to results/robot_eval.jsonl and per-family dumps to DUMP/<task>_s<seed>_<family>.npz for MetaCFR.
Usage: CUDA_VISIBLE_DEVICES=0 python scripts/robot_eval.py --task can --seed 0
"""
import argparse, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split, QDIR, FAMS
from models.world_model import WorldModel, fit_wm, wm_variant, wm_suffix
from features.factual import factual_features, FEATS
from truth.targets import event_errors
from cfrisk_synth import auroc, naurc, spearman
from provenance import git_info

DUMP = os.environ.get("CFRISK_DUMP", "/var/tmp/cfrisk/dump_robot")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/robot_eval.jsonl"); a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")); import heldout_guard; heldout_guard.check(a.seed)
    import torch
    torch.manual_seed(a.seed); t0 = time.time()
    D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz"))
    te = split(D, a.seed); assert np.array_equal(te, Q["split_test"])
    tr = np.where(~te)[0]; ev = Q["ev"]
    wm = fit_wm(a.seed, D["obs"][tr], D["act"][tr], D["nxt"][tr])   # default variant = WorldModel(seed, 20000, 512, 3e-3)
    t_fit = time.time() - t0
    train_X = np.concatenate([D["obs"][tr], D["act"][tr]], 1); act_sd = D["act"][tr].std(0) + 1e-8
    z, act, y_obs, c_obs = D["obs"][ev], D["act"][ev], D["nxt"][ev], D["contacts"][ev]
    H = D["act"].shape[1] // 7                                   # previous chunk of the same demo (logged history)
    pi = np.maximum(ev - H, 0); has_prev = (D["t"][ev] >= H) & (D["demo"][pi] == D["demo"][ev])
    z_prev = np.where(has_prev[:, None], D["obs"][pi], z)          # no history -> zero displacement
    rng = np.random.default_rng(a.seed)
    res = {"fit_s": t_fit, "n_train": int(len(tr)), "n_events": int(len(ev))}
    pooled_rr, pooled_oi = [], []
    os.makedirs(DUMP, exist_ok=True)
    for f in FAMS:
        ap_ = Q[f"{f}_ap"]
        feats, T_R, T_O = factual_features(wm, z, act, y_obs, ap_, c_obs, train_X, act_sd, z_prev=z_prev)
        e_rr, e_oi = event_errors(wm, z, Q[f"{f}_y_cf"], T_R, T_O)
        pooled_rr.append(e_rr); pooled_oi.append(e_oi)
        top = e_rr >= np.quantile(e_rr, 0.8); worse = e_rr > e_oi
        r = {"mean_e_rr": float(e_rr.mean()), "mean_e_oi": float(e_oi.mean()), "frac_rr_worse_event": float(worse.mean()),
             "share_err_top20": float(e_rr[top].sum() / e_rr.sum()),
             "contact_change_frac": float((Q[f"{f}_contacts_cf"] != c_obs).mean())}
        RA = ["ens_contrast", "contrast_norm", "ilo_coord"]
        rk = lambda x: np.argsort(np.argsort(x)) / max(len(x) - 1, 1)
        scores = dict(feats, rankavg=sum(rk(feats[k]) for k in RA), oracle=e_rr)
        for k, s in scores.items():
            r[k] = {"auroc_top20_e": auroc(s, top), "auroc_worse": auroc(s, worse), "spearman_e": spearman(s, e_rr),
                    "naurc_e": naurc(s, e_rr, rng)}
        res[f] = r
        np.savez_compressed(f"{DUMP}/{a.task}_s{a.seed}_{f}.npz", mech=a.task, policy="robot", p=28, seed=a.seed, family=f,
                            feat_names=np.array(FEATS), X=np.stack([feats[k] for k in FEATS], 1),
                            R_rr=e_rr, R_oi=e_oi, e_rr=e_rr, e_oi=e_oi, contacts_cf=Q[f"{f}_contacts_cf"])
    prr, poi = np.concatenate(pooled_rr), np.concatenate(pooled_oi)
    res["g2_pooled"] = {"share_err_top20": float(prr[prr >= np.quantile(prr, 0.8)].sum() / prr.sum()),
                        "mean_e_rr": float(prr.mean()), "mean_e_oi": float(poi.mean())}
    rec = {"exp": "robot_eval", "task": a.task, "seed": a.seed, "wm_variant": wm_variant(), "result": res, "wall_s": time.time() - t0, **git_info(),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "device": "cuda" if torch.cuda.is_available() else "cpu", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(ROOT, a.out), "a") as fh: fh.write(json.dumps(rec) + "\n")
    g = res["g2_pooled"]
    print(f"{a.task} s{a.seed}: top20 share {g['share_err_top20']:.3f}  RR {g['mean_e_rr']:.3f}  OI {g['mean_e_oi']:.3f}  "
          + "  ".join(f"{f}: rr {res[f]['mean_e_rr']:.3f} oi {res[f]['mean_e_oi']:.3f}" for f in FAMS))


if __name__ == "__main__":
    main()
