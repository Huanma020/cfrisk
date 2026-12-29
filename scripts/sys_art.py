"""A91 (review W3): Adaptive Residual Transport (ART, Ning 2026, arXiv 2612.09871) as a factual-only baseline on the two
populations. ART predicts Y(b) = mu(b) + K_ba r_a with K_ba = (B + A_ba D_a) S_a^{-1}, S_a = F_eps(B + D_a + N) (its Eq. 7/30),
where B is the covariance of the model error shared across actions, D_a the covariance of the disturbance at the logged action,
N the readout-error covariance and A_ba the map that carries the disturbance from action a to action b. Everything is fitted
on factual residuals of the target system alone; no twin outcome is used (t only enters the score).

Adaptation to our state-space systems (the paper's action is a force plus a scalar dial q on a grid, the state is a 2-D
endpoint read out from images); every departure is listed here:
- N = 0: states are observed directly, there is no learned readout. (Observation noise is shared by the factual and the twin
  outcome, so by ART's own model it belongs to the shared error.)
- B0 = diag(mean ensemble variance at the logged action) in standardised coordinates (ART propagates readout noise through an
  auxiliary regression; with no readout, ensemble disagreement is the standard factual proxy of model error). Shrinkage gamma
  exactly as ART: the largest gamma in {0, 1/4, 1/2, 3/4, 1} with C_j - gamma B0 >= eps_j at every anchor action.
- Per-action covariances C_j: ART uses 128 residuals per grid action; our actions are continuous (4-32 dims), so C(x) is the
  covariance of the k = 128 held-out factual residuals whose logged actions are nearest to x (actions standardised per dim).
- Candidates for A_ba (ART: constant / gain / rotation, degrees 0-5 over q): const A = I; gain A = sqrt(tau_b/tau_a) I with
  tau(x) = tr F(C(x) - B) and D_a = tau_a * S_bar (ART's gain-only candidate); full A = the Gaussian transport map from D_a to
  D_b (D_a = F(C(a) - B)), the multi-dimensional form of ART's gain x rotation (A D_a A' = D_b, as ART's A_ba satisfies).
  The frame guard of ART (2-D angle unwrapping) has no analogue and is omitted.
- Selection as ART: Gaussian NLL of disjoint factual validation residuals under F(B + D^(c)(x)); among candidates whose mean
  NLL excess over the best is <= one standard error, the simplest (const < gain < full).
- Residual pool: the held-out (test-split) factual transitions of the query set (4000 per Meta-World system, 2000 per
  ManiSkill system). Two-fold cross-fitting: queries of one half use covariances fitted on the other half (75% fit, 25% validation).
Score: state R2 pooled over the four families, as scripts/sys_w1.py (residual reuse = K = I, reproduced as a check).
-> results/sys_art.jsonl (one line per system)."""
import json, os, sys, glob
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FAMS = ["support", "local", "uniform", "flip"]
KNN = int(os.environ.get("ART_K", 128)); GAMMAS = [1.0, 0.75, 0.5, 0.25, 0.0]; NANCH = 200


def floor_eig(V, eps):
    """ART's F_eps: symmetrise, floor eigenvalues at eps (eps broadcast over a batch)."""
    V = (V + np.swapaxes(V, -1, -2)) / 2; w, U = np.linalg.eigh(V); w = np.maximum(w, np.asarray(eps)[..., None])
    return (U * w[..., None, :]) @ np.swapaxes(U, -1, -2)


def msqrt(V, inv=False):
    w, U = np.linalg.eigh((V + np.swapaxes(V, -1, -2)) / 2); w = np.maximum(w, 1e-12); w = w ** (-0.5 if inv else 0.5)
    return (U * w[..., None, :]) @ np.swapaxes(U, -1, -2)


def local_cov(X, R, Q, k):
    """Covariance (centred) of the residuals R at the k logged actions in X nearest to each row of Q."""
    out = np.empty((len(Q), R.shape[1], R.shape[1]))
    for s in range(0, len(Q), 500):
        d = ((Q[s:s + 500, None, :] - X[None]) ** 2).sum(-1); nn = np.argpartition(d, k - 1, axis=1)[:, :k]; Rn = R[nn]
        Rn = Rn - Rn.mean(1, keepdims=True); out[s:s + 500] = np.einsum("nki,nkj->nij", Rn, Rn) / (k - 1)
    return out


def fit_fold(Xf, Rf, Ef, rng):
    """Fit ART on one pool of factual residuals: returns B, the selected candidate and what is needed to predict."""
    n = len(Rf); p = rng.permutation(n); tr, va = p[: int(0.75 * n)], p[int(0.75 * n):]; Xt, Rt = Xf[tr], Rf[tr]; k = min(KNN, len(tr) - 1)
    B0 = np.diag((Ef[tr] ** 2).mean(0)); anch = Xt[rng.choice(len(tr), min(NANCH, len(tr)), replace=False)]; Ca = local_cov(Xt, Rt, anch, k)
    eps_a = np.maximum(5e-7 * np.trace(Ca, axis1=1, axis2=2), 1e-15); gam = 0.0
    for g in GAMMAS:
        if np.all(np.linalg.eigvalsh(Ca - g * B0).min(1) >= eps_a): gam = g; break
    B = gam * B0; Cg = np.cov(Rt.T); eg = max(5e-7 * np.trace(Cg), 1e-15); Dbar = floor_eig(Cg - B, eg); Sbar = Dbar / np.trace(Dbar)
    F = dict(B=B, Dbar=Dbar, Sbar=Sbar, Xt=Xt, Rt=Rt, k=k, gamma=gam, mean=Rt.mean(0))
    # validation NLL of the three candidate covariances
    Cv = local_cov(Xt, Rt, Xf[va], k); ev = np.maximum(5e-7 * np.trace(Cv, axis1=1, axis2=2), 1e-15); Dv = floor_eig(Cv - B, ev); tau = np.trace(Dv, axis1=1, axis2=2)
    S = dict(const=np.broadcast_to(B + Dbar, Cv.shape), gain=B + tau[:, None, None] * Sbar, full=B + Dv); x = Rf[va] - F["mean"]; L = {}
    for c, Sc in S.items():
        Sc = floor_eig(Sc, ev); sg, ld = np.linalg.slogdet(Sc); L[c] = 0.5 * (ld + np.einsum("ni,ni->n", x, np.linalg.solve(Sc, x[..., None])[..., 0]))
    best = min(L, key=lambda c: L[c].mean()); order = ["const", "gain", "full"]
    elig = [c for c in order if (L[c] - L[best]).mean() <= (L[c] - L[best]).std(ddof=1) / np.sqrt(len(va)) + 1e-15]
    F["sel"] = elig[0]; F["nll"] = {c: float(L[c].mean()) for c in L}; return F


def predict(F, Xa, Ra, Xb):
    """K_ba r_a for each candidate (queries: logged actions Xa, residuals Ra, alternative actions Xb)."""
    B, k = F["B"], F["k"]; Ca = local_cov(F["Xt"], F["Rt"], Xa, k); Cb = local_cov(F["Xt"], F["Rt"], Xb, k)
    ea = np.maximum(5e-7 * np.trace(Ca, axis1=1, axis2=2), 1e-15); eb = np.maximum(5e-7 * np.trace(Cb, axis1=1, axis2=2), 1e-15)
    Da = floor_eig(Ca - B, ea); Db = floor_eig(Cb - B, eb); ta = np.trace(Da, axis1=1, axis2=2); tb = np.trace(Db, axis1=1, axis2=2); out = {}
    for c in ("const", "gain", "full"):
        if c == "const": D_ = np.broadcast_to(F["Dbar"], Ca.shape); AD = D_
        elif c == "gain": D_ = ta[:, None, None] * F["Sbar"]; AD = np.sqrt(tb / ta)[:, None, None] * D_
        else:
            D_ = Da; h = msqrt(Da); hi = msqrt(Da, inv=True); A = hi @ msqrt(h @ Db @ h) @ hi; AD = A @ Da
        S_ = floor_eig(B + D_, ea); K = np.swapaxes(np.linalg.solve(np.swapaxes(S_, -1, -2), np.swapaxes(B + AD, -1, -2)), -1, -2)   # (B + A D) S^-1
        out[c] = np.einsum("nij,nj->ni", K, Ra)
    return out


def one(args):
    sid, abp, datp = args
    try:
        z = np.load(abp); d = np.load(datp); m = z["active"]; na = int(z["n_act"]); ev = d["ev"]; r = z["r"][:, m].astype(np.float64); E = z["ens_a"][:, m].astype(np.float64)
        act = d["act"][ev][:, :na].astype(np.float64); sd = act.std(0) + 1e-6; Xa = act / sd; n = len(r); rng = np.random.default_rng(0); half = rng.permutation(n) % 2
        num = {c: 0.0 for c in ("rr", "oi", "const", "gain", "full", "art")}; sst = 0.0; info = []
        fits = {h: fit_fold(Xa[half != h], r[half != h], E[half != h], np.random.default_rng(1 + h)) for h in (0, 1)}
        for f in FAMS:
            c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64); Xb = d[f"{f}_ap"][:, :na].astype(np.float64) / sd; sst += float((t * t).sum())
            num["rr"] += float(((t - c - r) ** 2).sum()); num["oi"] += float(((t - c) ** 2).sum())
            for h in (0, 1):
                q = half == h; P = predict(fits[h], Xa[q], r[q], Xb[q])
                for cnd, kr in P.items():
                    e = float(((t[q] - c[q] - kr) ** 2).sum()); num[cnd] += e
                    if cnd == fits[h]["sel"]: num["art"] += e
        res = {k: 1 - v / sst for k, v in num.items()}
        return dict(exp="sys_art", sys=sid, D=int(m.sum()), k=KNN, **res, sel=[fits[0]["sel"], fits[1]["sel"]], gamma=[fits[0]["gamma"], fits[1]["gamma"]])
    except Exception as e:
        return dict(exp="sys_art", sys=sid, error=repr(e)[:200])


if __name__ == "__main__":
    jobs = []
    for pop in ("sys1", "sysms"):
        base = os.path.expanduser(f"~/cfrisk_data/{pop}")
        for p in sorted(glob.glob(f"{base}/ab/*.npz")):
            s = os.path.basename(p)[:-4]; jobs.append((s, p, f"{base}/data/{s}.npz"))
    want = sys.argv[1:]
    if want: jobs = [j for j in jobs if j[0] in want]
    outp = os.path.join(ROOT, os.environ.get("ART_OUT", "results/sys_art.jsonl")); NP = int(os.environ.get("NP", 30))
    with Pool(NP) as pool:
        for r in pool.imap_unordered(one, jobs):
            open(outp, "a").write(json.dumps(r) + "\n"); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
