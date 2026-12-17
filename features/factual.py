"""Factual-only features for a counterfactual query q = (z, a, y_obs, a') (DESIGN 3.1).

Uses only: the world model (trained on factual transitions), the training transitions, and the query itself.
MUST NOT import truth/ (tests/test_no_truth_import.py enforces this). All model quantities are in standardised
increment units, so they are comparable across coordinates.
"""
import numpy as np

FEATS = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord",
         "contacts_obs",
         # v2 (ASSUMPTIONS M7, DESIGN 3.1 "robot extras"): velocity proxy, gripper change, split action distance, peaks
         "vel_proxy", "grip_change", "act_dist_pos", "act_dist_rot", "contrast_max", "ens_contrast_max"]


def knn_dist(Q, X, chunk=4096):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, s = X.mean(0), X.std(0) + 1e-8
    Xt = torch.tensor((X - m) / s, dtype=torch.float32, device=dev); out = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q = torch.tensor((Q[i:i + chunk] - m) / s, dtype=torch.float32, device=dev)
        out[i:i + chunk] = torch.cdist(q, Xt).min(1).values.cpu().numpy()
    return out


def factual_features(wm, z, a, y_obs, ap, contacts_obs, train_X, act_sd, z_prev=None):
    """Returns (features dict, T_R, T_O) with T_R / T_O as standardised increments relative to z."""
    P, Pp = wm.all_std(z, a), wm.all_std(z, ap)                  # (E, n, D)
    mu, mup = P.mean(0), Pp.mean(0)
    c = mup - mu
    y_std = wm.to_std(z, y_obs)
    T_R, T_O = y_std + c, mup                                     # in increment units: compare with to_std(z, Y(a'))
    v_a, v_b = wm.var_std(z, a), wm.var_std(z, ap)
    f = {"act_dist": np.sqrt((((ap - a) / act_sd) ** 2).sum(1)),
         "contrast_norm": (c ** 2).sum(1),
         "ens_contrast": (((Pp - P) - c[None]) ** 2).sum(-1).mean(0),
         "ens_pred": ((Pp - mup[None]) ** 2).sum(-1).mean(0),
         "knn": knn_dist(np.concatenate([z, ap], 1), train_X),
         "sig2_ap": v_b.sum(1),
         "robs": ((y_std - mu) ** 2).sum(1),
         "ilo_scalar": (np.sqrt(v_b.sum(1)) - np.sqrt(v_a.sum(1))) ** 2,
         "ilo_coord": ((np.sqrt(v_b) - np.sqrt(v_a)) ** 2).sum(1),
         "contacts_obs": np.asarray(contacts_obs, float)}
    # v2. Actions are H x 7 chunks: [dpos(3), drot(3), gripper(1)] per step.
    H = a.shape[1] // 7
    d = ((ap - a) / act_sd).reshape(len(a), H, 7)
    f["act_dist_pos"] = np.sqrt((d[:, :, :3] ** 2).sum((1, 2)))
    f["act_dist_rot"] = np.sqrt((d[:, :, 3:6] ** 2).sum((1, 2)))
    f["grip_change"] = np.abs((ap - a).reshape(len(a), H, 7)[:, :, 6]).mean(1)
    f["contrast_max"] = np.abs(c).max(1)
    f["ens_contrast_max"] = (((Pp - P) - c[None]) ** 2).mean(0).max(1)
    if z_prev is None:
        f["vel_proxy"] = np.zeros(len(z))
    else:                                   # standardised previous-chunk displacement (logged history, factual)
        f["vel_proxy"] = (wm.to_std(z_prev, z) ** 2).sum(1)
    return f, T_R, T_O


COORD_SIGNALS = ["ens_contrast", "contrast", "robs", "sig2_ap", "ilo"]
COORD_STATS = ["max", "top3share", "median"]
FEATS_V3 = [f"{s}_{t}" for s in COORD_SIGNALS for t in COORD_STATS]


def coord_features(wm, z, a, y_obs, ap):
    """A12 item 3 (feature set v3): task-agnostic summaries of the per-coordinate contributions of each signal.
    For a non-negative vector v over the D coordinates: max, top-3 share (sum of 3 largest / sum), median."""
    P, Pp = wm.all_std(z, a), wm.all_std(z, ap)
    mu, mup = P.mean(0), Pp.mean(0); c = mup - mu
    v_a, v_b = wm.var_std(z, a), wm.var_std(z, ap)
    V = {"ens_contrast": (((Pp - P) - c[None]) ** 2).mean(0), "contrast": c ** 2,
         "robs": (wm.to_std(z, y_obs) - mu) ** 2, "sig2_ap": v_b, "ilo": (np.sqrt(v_b) - np.sqrt(v_a)) ** 2}
    out = {}
    for s, v in V.items():
        srt = np.sort(v, 1)[:, ::-1]; tot = srt.sum(1) + 1e-12
        out[f"{s}_max"] = srt[:, 0]; out[f"{s}_top3share"] = srt[:, :3].sum(1) / tot; out[f"{s}_median"] = np.median(v, 1)
    return out


FEATS_AUX = ["aux_dev", "aux_dev_max", "aux_ens_contrast", "ens10_contrast", "aux_dev_rel"]


def aux_features(wm, aux, z, a, ap):
    """A16: features from an independently trained auxiliary ensemble `aux` (factual data only, same training split).
    The residual-reuse estimate still uses wm; aux only scores it. aux_dev = ||c_aux - c_wm||^2 approximates the
    contrast error of wm's contrast (the e_Delta term); aux_ens_contrast = aux's own contrast spread; ens10_contrast =
    contrast spread over all 10 members; aux_dev_rel = aux_dev / (aux_ens_contrast + wm ens_contrast)."""
    P, Pp = wm.all_std(z, a), wm.all_std(z, ap)
    Q, Qp = aux.predict_all(np.concatenate([z, a], 1)), aux.predict_all(np.concatenate([z, ap], 1))
    c, ca = (Pp - P).mean(0), (Qp - Q).mean(0)
    d = (ca - c) ** 2
    e_wm = (((Pp - P) - c[None]) ** 2).sum(-1).mean(0); e_aux = (((Qp - Q) - ca[None]) ** 2).sum(-1).mean(0)
    C10 = np.concatenate([Pp - P, Qp - Q], 0)
    return {"aux_dev": d.sum(1), "aux_dev_max": d.max(1), "aux_ens_contrast": e_aux,
            "ens10_contrast": ((C10 - C10.mean(0)[None]) ** 2).sum(-1).mean(0), "aux_dev_rel": d.sum(1) / (e_aux + e_wm + 1e-12)}
