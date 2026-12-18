"""Factual proxy events for in-task calibration of MetaCFR (ASSUMPTIONS M8). Uses ONLY logged transitions (no twin labels).

Anchor i = a logged transition (z_i, a_i, y_i). Partner j = a logged transition from ANOTHER demo whose state is among
the k nearest to z_i (standardised obs; k drawn per anchor so that action distances vary). The proxy query is
(z_i, a_i, y_i, a' = a_j) and its proxy label is the residual-reuse error against j's own logged increment:
    e_proxy = || to_std(z_j, y_j) - T_R ||^2,   T_R = to_std(z_i, y_i) + mu(z_i, a_j) - mu(z_i, a_i).
The state mismatch z_j != z_i adds error; the label is a proxy, not the twin counterfactual.
"""
import numpy as np


def partners(obs, demo, rng, n_anchor, kmax=32, chunk=2048):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, s = obs.mean(0), obs.std(0) + 1e-8
    Z = torch.tensor((obs - m) / s, dtype=torch.float32, device=dev)
    anc = rng.choice(len(obs), size=min(n_anchor, len(obs)), replace=False)
    dcode = np.unique(demo, return_inverse=True)[1]; dt = torch.tensor(dcode, device=dev)
    kk = rng.integers(1, kmax + 1, size=len(anc))                     # rank of the partner among the neighbours
    out = np.empty(len(anc), int); dist = np.empty(len(anc))
    for b in range(0, len(anc), chunk):
        a = torch.tensor(anc[b:b + chunk], device=dev)
        D = torch.cdist(Z[a], Z); D[dt[a][:, None] == dt[None, :]] = float("inf")
        v, ix = D.topk(kmax, largest=False)
        sel = torch.tensor(kk[b:b + chunk] - 1, device=dev)
        out[b:b + chunk] = ix.gather(1, sel[:, None])[:, 0].cpu().numpy(); dist[b:b + chunk] = v.gather(1, sel[:, None])[:, 0].cpu().numpy()
    return anc, out, dist, kk


def proxy_label(wm, z_i, y_i, a_i, z_j, y_j, a_j):
    mu_a, mu_b = wm.all_std(z_i, a_i).mean(0), wm.all_std(z_i, a_j).mean(0)
    T_R = wm.to_std(z_i, y_i) + mu_b - mu_a
    return ((wm.to_std(z_j, y_j) - T_R) ** 2).sum(1)


def proxy_label_corr(wm, z_i, y_i, a_i, z_j, y_j, a_j):
    """M8b: model-corrected partner outcome. j's increment is moved to state z_i with the world model,
    inc_j + mu(z_i, a_j) - mu(z_j, a_j), removing the first-order state-mismatch term."""
    mu_a, mu_b = wm.all_std(z_i, a_i).mean(0), wm.all_std(z_i, a_j).mean(0)
    mu_jj = wm.all_std(z_j, a_j).mean(0)
    T_R = wm.to_std(z_i, y_i) + mu_b - mu_a
    return ((wm.to_std(z_j, y_j) + mu_b - mu_jj - T_R) ** 2).sum(1)


def temporal_partners(demo, t, rng, n_anchor, kmax=8, idx_pool=None):
    """A19: partner j = i + k (k in 1..kmax) in the SAME demo (logged order); tiny state mismatch, local-type a'."""
    pool = np.arange(len(demo)) if idx_pool is None else idx_pool
    k = rng.integers(1, kmax + 1, size=len(pool) * 2)
    cand = np.repeat(pool, 2); j = cand + k
    ok = (j < len(demo)) & (demo[np.minimum(j, len(demo) - 1)] == demo[cand]) & (t[np.minimum(j, len(demo) - 1)] == t[cand] + k)
    cand, j, k = cand[ok], j[ok], k[ok]
    sel = rng.choice(len(cand), size=min(n_anchor, len(cand)), replace=False)
    return cand[sel], j[sel], k[sel]
