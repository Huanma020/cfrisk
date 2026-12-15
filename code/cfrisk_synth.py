"""cfrisk_synth.py: factual-only detection of untrustworthy residual-reuse counterfactuals on TwinWorld.

Project cf_risk (sister of cfnoise). Residual reuse (Balestriero, LeCun, Varaku, arXiv 2611.24778, eq. 6/8):
    T_R(q) = y_obs + mu_hat(z,a') - mu_hat(z,a),   query q = (z, a, y_obs, a')
Its expected error splits exactly (paper eq. 16):
    E||T_R - Y(a')||^2 = tr Var(Delta) + ||e_Delta||^2,   Delta = Y(a') - Y(a) under the SAME disturbance,
    e_Delta = (mu_hat(a') - mu_hat(a)) - (mu(a') - mu(a)).
Only the second term is learnable; the first (interaction) is not identified by factual data (paper thm 2.2),
but factual laws bound it:  lower  sum_j W2^2(law Y_j(a), law Y_j(a'))  >=  sum_j (sd_j(a') - sd_j(a))^2
                            upper  ||T_R - Y(a')|| <= ||y_obs - mu_hat(a)|| + ||Y(a') - mu_hat(a')||   (per event)
The upper bound's second term is a FACTUAL residual at (z,a'), so split conformal gives a coverage guarantee
whenever (z,a') is exchangeable with the calibration transitions ('support' queries).

Ground truth is exact: TwinWorld replays the same eps under a' (twin branch), and Monte Carlo over eps gives
query-level risks and the interaction / contrast decomposition.

TwinWorld is copied from cf_research/code/cfnoise_synth.py (cfnoise project) and extended with mode 'rotate':
the additive noise is rotated by an action-dependent angle. Because eps is isotropic Gaussian, the factual law
of Y(a) is identical for every a, yet the same-event coupling changes with a: an interaction NO factual score
can see (the blind-spot control, H2).

numpy only (models are random-Fourier-feature ridge ensembles). Usage:
    python3 cfrisk_synth.py --lam 1.0 --seed 0 --out results/day1.jsonl
Seeds 20-29 are held-out evaluation seeds: refused unless --heldout is given.
"""
import argparse, json, math, os, time
import numpy as np

# --------------------------------------------------------------------------- environment
class TwinWorld:
    def __init__(self, d=6, p=2, h=0.1, lam=0.0, sigma0=1.0, wall=None, rot=0.0, omega=3.0, gold_amp=1.0, seed=0,
                 contact=0.0, restitution=0.5):
        r = np.random.default_rng(seed)
        self.contact, self.restitution = contact, restitution   # cfrisk Day-1 step 4: strong-contact variant
        self.d, self.p, self.h, self.lam, self.sigma0, self.wall, self.rot = d, p, h, lam, sigma0, wall, rot
        self.W1 = r.normal(size=(d, d)) / math.sqrt(d)
        self.B = r.normal(size=(d, p)) / math.sqrt(p)
        self.Wg = r.normal(size=(d, d)) / math.sqrt(d)
        self.Bg = r.normal(size=(d, p)) / math.sqrt(p)
        q, _ = np.linalg.qr(r.normal(size=(d, 2)))
        self.u_gold, self.u_noise = q[:, 0], q[:, 1]
        self.omega, self.gold_amp = omega, gold_amp
        self.eps_dim = 2 * d

    def gold(self, z):
        return self.gold_amp / (1 + np.exp(-4 * z @ self.u_gold))

    def s_add(self, z):
        return self.sigma0 * (0.1 + 1 / (1 + np.exp(-4 * z @ self.u_noise)))

    def drift(self, z, a):
        return np.tanh(z @ self.W1.T) + a @ self.B.T + self.gold(z)[..., None] * np.sin(self.omega * (z @ self.Wg.T) + a @ self.Bg.T)

    def step(self, z, a, eps):
        d = self.d
        e = eps[..., :d]
        if self.rot > 0:                     # rotate coordinate pairs by an action-dependent angle: law unchanged, coupling changes
            th = self.rot * math.pi * a[..., 0]
            c, s = np.cos(th), np.sin(th)
            e = e.copy()
            for j in range(0, d - 1, 2):
                x0, x1 = e[..., j].copy(), e[..., j + 1].copy()
                e[..., j], e[..., j + 1] = c * x0 - s * x1, s * x0 + c * x1
        noise = self.s_add(z)[..., None] * e
        if self.lam > 0:                     # gain fault: noise scales with the commanded effect (first-order interaction)
            noise = noise + self.lam * self.sigma0 * (a @ self.B.T) * eps[..., d:]
        y = z + self.h * (self.drift(z, a) + noise)
        if self.wall is not None and self.contact > 0:
            # strong contact (mechanism 'contact'): when the pre-contact position crosses the wall, (i) the body bounces
            # back with restitution r, and (ii) wall friction sticks the tangential coordinates, cancelling a fraction
            # `contact` of the commanded tangential effect. Whether contact happens depends on the disturbance, so the
            # action response is gated by eps: Y(a') - Y(a) varies with eps (interaction), unlike the clip-only wall.
            pen = y[..., 0] - self.wall
            hit = (pen > 0).astype(y.dtype)
            u = a @ self.B.T
            y = y.copy()
            y[..., 0] = np.where(pen > 0, self.wall - self.restitution * pen, y[..., 0])
            y[..., 1:] = y[..., 1:] - self.contact * self.h * hit[..., None] * u[..., 1:]
        elif self.wall is not None:          # inelastic contact on coordinate 0
            y[..., 0] = np.minimum(y[..., 0], self.wall)
        return y

    def sample_eps(self, rng, shape):
        return rng.normal(size=tuple(shape) + (self.eps_dim,))

def sample_states(rng, n, d, box=2.0, wall=None):
    z = rng.uniform(-box, box, size=(n, d))
    if wall is not None:
        z[:, 0] = wall - np.abs(rng.normal(0, 0.15, size=n))
    return z

def sample_actions(rng, z, p, policy="uniform"):
    if policy == "uniform":
        return rng.uniform(-1, 1, size=(z.shape[0], p))
    k = min(p, z.shape[1])                       # narrow behaviour policy: action mostly set by the state
    base = np.zeros((z.shape[0], p)); base[:, :k] = np.tanh(z[:, :k] * 1.5)
    return np.clip(base + 0.15 * rng.normal(size=(z.shape[0], p)), -1, 1)

def query_actions(rng, z, a, p, family, policy):
    if family == "support":                      # fresh draw from the behaviour policy: exchangeable with the logs
        return sample_actions(rng, z, p, policy)
    if family == "local":
        return np.clip(a + 0.3 * rng.normal(size=a.shape), -1, 1)
    if family == "uniform":
        return rng.uniform(-1, 1, size=a.shape)
    if family == "flip":
        return -a
    raise ValueError(family)

# --------------------------------------------------------------------------- models: RFF ridge ensembles
class RFF:
    """Random Fourier features ridge regression, multi-output. Inputs standardised with training stats."""
    def __init__(self, D=512, ell=1.0, reg=1e-3, seed=0):
        self.D, self.ell, self.reg, self.seed = D, ell, reg, seed
    def _phi(self, X):
        Xs = (X - self.m) / self.s
        return math.sqrt(2.0 / self.D) * np.cos(Xs @ self.W + self.b)
    def fit(self, X, Y):
        r = np.random.default_rng(self.seed)
        self.m, self.s = X.mean(0), X.std(0) + 1e-8
        self.W = r.normal(size=(X.shape[1], self.D)) / self.ell
        self.b = r.uniform(0, 2 * math.pi, size=self.D)
        P = self._phi(X)
        A = P.T @ P + self.reg * len(X) * np.eye(self.D)
        self.coef = np.linalg.solve(A, P.T @ Y)
        return self
    def predict(self, X):
        return self._phi(X) @ self.coef

class Ensemble:
    """E bootstrap members predicting the increment y - z."""
    def __init__(self, E=5, seed=0, **kw):
        self.E, self.seed, self.kw = E, seed, kw
    def fit(self, Z, A, Y, bootstrap=True):
        r = np.random.default_rng(self.seed)
        X, T = np.concatenate([Z, A], 1), Y - Z
        self.members = []
        for k in range(self.E):
            idx = r.integers(0, len(X), len(X)) if bootstrap else np.arange(len(X))
            self.members.append(RFF(seed=self.seed * 1000 + k, **self.kw).fit(X[idx], T[idx]))
        return self
    def all(self, z, a):                                   # (E, n, d) predicted next states
        X = np.concatenate([z, a], 1)
        return np.stack([m.predict(X) for m in self.members]) + z[None]
    def mean(self, z, a):
        return self.all(z, a).mean(0)

def crossfit_residuals(Z, A, Y, K, seed, **kw):
    """Out-of-fold residual vectors (n, d); their squares are targets of noise var + fold-model error."""
    n = len(Z); folds = np.arange(n) % K; R = np.zeros_like(Y)
    for k in range(K):
        tr, te = folds != k, folds == k
        m = Ensemble(E=1, seed=seed + 101 * k, **kw).fit(Z[tr], A[tr], Y[tr], bootstrap=False)
        R[te] = Y[te] - m.mean(Z[te], A[te])
    return R

def nn_in_z(Z, chunk=1024):
    """Index of the nearest OTHER training point in state space (standardised)."""
    m, s = Z.mean(0), Z.std(0) + 1e-8; Q = (Z - m) / s; q2 = (Q ** 2).sum(1); out = np.empty(len(Q), int)
    for i in range(0, len(Q), chunk):
        d2 = q2[i:i + chunk, None] + q2[None] - 2 * Q[i:i + chunk] @ Q.T
        d2[np.arange(d2.shape[0]), np.arange(i, i + d2.shape[0])] = np.inf
        out[i:i + chunk] = d2.argmin(1)
    return out

class PairContrastModel:
    """Factual-only regressor of the contrast error ||e(z,a') - e(z,a)||^2 (paper eq. 16, learnable term).
    Supervision: factual neighbour pairs (z_i,a_i),(z_j,a_j) with z_j the nearest other state. Their residuals come
    from INDEPENDENT disturbances, so E||r_i - r_j||^2 = ||e_i - e_j||^2 + s2_i + s2_j: subtracting the predicted noise
    variances leaves a target that needs no coupling assumption. Inputs (z, a, a'-a)."""
    def __init__(self, seed=0, **kw):
        self.r = RFF(seed=seed + 13, **kw)
    def fit(self, Z, A, R, V):
        j = nn_in_z(Z)
        t = ((R - R[j]) ** 2).sum(-1) - V[np.arange(len(Z))] - V[j]
        self.r.fit(np.concatenate([Z, A, A[j] - A], 1), t[:, None]); return self
    def __call__(self, z, a, ap):
        return np.maximum(self.r.predict(np.concatenate([z, a, ap - a], 1))[:, 0], 0.0)

class VarModel:
    """Per-coordinate variance sigma_j^2(z,a) by RFF ridge on cross-fitted squared residuals (floored).
    Same role as cfnoise's 'za' VarHead; cfnoise owns the noise-estimation contribution, cf_risk only uses it."""
    def __init__(self, seed=0, **kw):
        self.r = RFF(seed=seed + 7, **kw)
    def fit(self, Z, A, R2):
        self.floor = 1e-3 * R2.mean(0)
        self.r.fit(np.concatenate([Z, A], 1), R2); return self
    def __call__(self, z, a):
        return np.maximum(self.r.predict(np.concatenate([z, a], 1)), self.floor)

# --------------------------------------------------------------------------- metrics
def ranks(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r

def auroc(score, label):
    label = label.astype(bool); n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = ranks(score)
    return float((r[label].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))

def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])

def aurc(score, loss):
    """Area under the selective-risk curve: accept the lowest-score queries first."""
    o = np.argsort(score, kind="mergesort")
    return float((np.cumsum(loss[o]) / np.arange(1, len(loss) + 1)).mean())

def naurc(score, loss, rng):
    """0 = oracle ordering by the loss itself, 1 = random ordering."""
    orc = aurc(loss, loss); rnd = np.mean([aurc(rng.permutation(len(loss)).astype(float), loss) for _ in range(5)])
    return float((aurc(score, loss) - orc) / max(rnd - orc, 1e-12))

def knn_dist(Xq, Xtr, chunk=1024):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-8
    Q, Tr = (Xq - m) / s, (Xtr - m) / s
    t2 = (Tr ** 2).sum(1); out = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        d2 = (q ** 2).sum(1)[:, None] + t2[None] - 2 * q @ Tr.T
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0))
    return out

def conformal_q(s, alpha):
    n = len(s); k = int(math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(s)[min(k, n) - 1]) if k <= n else float("inf")

# factual-only features saved for the cross-system detector (no oracle quantities here)
FEATS = ["act_dist", "contrast_norm", "ens_pred", "ens_contrast", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord", "pair"]

# --------------------------------------------------------------------------- experiment
def mech_name(a):
    if a.rot: return "rot%g" % a.rot
    if a.wall is not None and a.wall < 99: return "contact" if getattr(a, "contact", 0) > 0 else "wall"
    return "lam%g" % a.lam

def run(a):
    if 20 <= a.seed <= 29 and not a.heldout:
        raise SystemExit("seeds 20-29 are held-out evaluation seeds; pass --heldout only for frozen final runs")
    env = TwinWorld(d=a.d, p=a.p, h=a.h, lam=a.lam, sigma0=a.sigma0,
                    wall=(a.wall if a.wall is not None and a.wall < 99 else None), rot=a.rot, seed=a.env_seed,
                    contact=a.contact, restitution=a.restitution)
    rng = np.random.default_rng(a.seed)
    kw = dict(D=a.D, ell=a.ell, reg=a.reg)
    # factual logs: training set and a disjoint calibration set from the same behaviour policy
    N = a.n_train
    Z = sample_states(rng, N, a.d, wall=env.wall); A = sample_actions(rng, Z, a.p, a.policy)
    Y = env.step(Z, A, env.sample_eps(rng, (N,)))
    Zc = sample_states(rng, a.n_cal, a.d, wall=env.wall); Ac = sample_actions(rng, Zc, a.p, a.policy)
    Yc = env.step(Zc, Ac, env.sample_eps(rng, (a.n_cal,)))
    t0 = time.time()
    if a.backend == "torch":                     # Day-1 step 5: MLP ensembles (code/torch_models.py); RFF kept as --backend rff
        from torch_models import TorchEnsemble, crossfit_residuals_torch, TorchReg
        tkw = dict(width=a.width, depth=3, lr=a.lr, steps=a.steps, batch=a.batch, cosine=bool(a.cosine), wd=a.wd)
        ens = TorchEnsemble(E=a.E, seed=a.seed, **tkw).fit(Z, A, Y)
        Rcf = crossfit_residuals_torch(Z, A, Y, a.K, a.seed, **tkw)
        var = VarModel(seed=a.seed, **kw); var.r = TorchReg(seed=a.seed + 7, **tkw); var.fit(Z, A, Rcf ** 2)
        pair = PairContrastModel(seed=a.seed, **kw); pair.r = TorchReg(seed=a.seed + 13, **tkw)
        pair.fit(Z, A, Rcf, var(Z, A).sum(-1))
    else:
        ens = Ensemble(E=a.E, seed=a.seed, **kw).fit(Z, A, Y)
        Rcf = crossfit_residuals(Z, A, Y, a.K, a.seed, **kw)
        var = VarModel(seed=a.seed, **kw).fit(Z, A, Rcf ** 2)
        pair = PairContrastModel(seed=a.seed, **kw).fit(Z, A, Rcf, var(Z, A).sum(-1))
    t_fit = time.time() - t0
    # factual-only calibration of the ensemble-variance scale (ablation 'cal')
    pc = ens.all(Zc, Ac); mc = pc.mean(0)
    ev_c = ((pc - mc[None]) ** 2).sum(-1).mean(0)
    excess = ((Yc - mc) ** 2).sum(-1) - var(Zc, Ac).sum(-1)
    scale = float(max(1.0, excess.mean() / max(ev_c.mean(), 1e-12)))
    s_res = np.sqrt(((Yc - mc) ** 2).sum(-1))                                   # conformal scores
    s_nrm = s_res / np.sqrt(var(Zc, Ac).sum(-1))
    q_abs, q_nrm = conformal_q(s_res, a.alpha), conformal_q(s_nrm, a.alpha)
    out = {"fit_s": t_fit, "ens_scale": scale, "q_abs": q_abs}
    for fam in a.families:
        n = a.n_q
        z = sample_states(rng, n, a.d, wall=env.wall); act = sample_actions(rng, z, a.p, a.policy)
        ap = query_actions(rng, z, act, a.p, fam, a.policy)
        eps = env.sample_eps(rng, (n,))
        y_obs, y_cf = env.step(z, act, eps), env.step(z, ap, eps)                 # factual event and its twin
        P, Pp = ens.all(z, act), ens.all(z, ap)
        mu, mup = P.mean(0), Pp.mean(0)
        c = mup - mu
        rr, oi = y_obs + c, mup
        e_rr, e_oi = ((rr - y_cf) ** 2).sum(-1), ((oi - y_cf) ** 2).sum(-1)
        # query-level truth by Monte Carlo over eps (exact up to MC error)
        E2 = env.sample_eps(rng, (a.M, n))
        Ya, Yb = env.step(z[None], act[None], E2), env.step(z[None], ap[None], E2)
        R_rr = ((Ya + c[None] - Yb) ** 2).sum(-1).mean(0)
        R_oi = ((mup[None] - Yb) ** 2).sum(-1).mean(0)
        Dl = Yb - Ya
        inter = Dl.var(0).sum(-1)                                                  # tr Var(Delta)
        contr = ((Dl.mean(0) - c) ** 2).sum(-1)                                    # ||e_Delta||^2
        rho_q = inter / np.maximum(Yb.var(0).sum(-1), 1e-12)                       # per-query interaction ratio (scale-free)
        # factual lower bound with the true laws. The two marginals MUST come from independent draws: with shared
        # eps the sample sds differ only through the coupling, which leaks the interaction (caught by the rot check).
        sd_a = Ya.std(0)
        sd_b = env.step(z[None], ap[None], env.sample_eps(rng, (a.M, n))).std(0)
        ilo_true = ((sd_b - sd_a) ** 2).sum(-1)
        # factual-only scores
        v_a, v_b = var(z, act), var(z, ap)
        ev_b = ((Pp - mup[None]) ** 2).sum(-1).mean(0)
        ev_c = ((Pp - P - c[None]) ** 2).sum(-1).mean(0)
        ilo_s = (np.sqrt(v_b.sum(-1)) - np.sqrt(v_a.sum(-1))) ** 2
        ilo_c = ((np.sqrt(v_b) - np.sqrt(v_a)) ** 2).sum(-1)
        robs = ((y_obs - mu) ** 2).sum(-1)
        cfr = ev_c + ilo_c
        cfr_cal = scale * ev_c + ilo_c
        cfr_cond = ev_c + ilo_c * robs / v_a.sum(-1)
        R_oi_hat = v_b.sum(-1) + scale * ev_b
        g = pair(z, act, ap)
        iup = (np.sqrt(v_b.sum(-1)) + np.sqrt(v_a.sum(-1))) ** 2                 # worst-coupling upper bound of tr Var(Delta)
        scores = {"ens_pred": ev_b, "ens_contrast": ev_c, "knn": knn_dist(np.concatenate([z, ap], 1), np.concatenate([Z, A], 1)),
                  "act_dist": np.sqrt(((ap - act) ** 2).sum(-1)), "sig2_ap": v_b.sum(-1), "robs": robs,
                  "ilo_scalar": ilo_s, "ilo_coord": ilo_c, "cfr": cfr, "cfr_cal": cfr_cal, "cfr_cond": cfr_cond,
                  "rho_hat": cfr_cal / v_b.sum(-1),
                  "contrast_norm": (c ** 2).sum(-1),
                  "rankavg": ranks(ev_c) + ranks((c ** 2).sum(-1)) + ranks(ilo_c),
                  "pair": g, "pair_lo": g + ilo_c, "pair_up": g + iup, "pair_ens": g + ev_c + ilo_c, "ilo_true": ilo_true, "oracle_ilo_true": ilo_true + ev_c, "oracle": R_rr}
        top_q = R_rr >= np.quantile(R_rr, 0.8); top_e = e_rr >= np.quantile(e_rr, 0.8); worse = R_rr > R_oi
        res = {"mean_R_rr": float(R_rr.mean()), "mean_R_oi": float(R_oi.mean()), "frac_rr_worse": float(worse.mean()),
               "share_interaction": float(inter.sum() / (inter.sum() + contr.sum())),
               "share_err_top20": float(e_rr[top_e].sum() / e_rr.sum()),
               "corr_inter_ilo_true": spearman(inter, ilo_true) if a.d > 0 else None}
        for k, s in scores.items():
            res[k] = {"auroc_top20_q": auroc(s, top_q), "auroc_top20_e": auroc(s, top_e), "auroc_worse": auroc(s, worse),
                      "spearman_q": spearman(s, R_rr), "naurc_e": naurc(s, e_rr, rng),
                      "auroc_top20_inter": auroc(s, inter >= np.quantile(inter, 0.8)) if inter.max() > 1e-12 else None,
                      "auroc_top20_contr": auroc(s, contr >= np.quantile(contr, 0.8)),
                      "auroc_top20_rho": auroc(s, rho_q >= np.quantile(rho_q, 0.8)) if inter.max() > 1e-12 else None}
        res["switch_pair_lo"] = float(np.where(g + ilo_c < v_b.sum(-1) + scale * ev_b, e_rr, e_oi).mean())
        res["switch_pair_up"] = float(np.where(g + iup < v_b.sum(-1) + scale * ev_b, e_rr, e_oi).mean())
        sw = cfr_cal < R_oi_hat                                                    # switch: trust residual reuse only here
        res["switch"] = {"always_rr": float(e_rr.mean()), "always_oi": float(e_oi.mean()),
                         "cfr_switch": float(np.where(sw, e_rr, e_oi).mean()), "frac_rr_used": float(sw.mean()),
                         "oracle_q_switch": float(np.where(R_rr <= R_oi, e_rr, e_oi).mean()),
                         "oracle_event_min": float(np.minimum(e_rr, e_oi).mean())}
        cert = ilo_s >= v_b.sum(-1)                                                # factual lower bound alone says RR loses
        res["certified_untrusted"] = {"frac": float(cert.mean()), "precision": float(worse[cert].mean()) if cert.any() else None}
        U = np.sqrt(robs) + q_abs; Un = np.sqrt(robs) + q_nrm * np.sqrt(v_b.sum(-1))
        er = np.sqrt(e_rr)
        res["conformal"] = {"cov_abs": float((er <= U).mean()), "cov_nrm": float((er <= Un).mean()),
                            "cov_oi_abs": float((np.sqrt(e_oi) <= q_abs).mean()),
                            "tight_abs": float((U ** 2).mean() / e_rr.mean()), "tight_nrm": float((Un ** 2).mean() / e_rr.mean())}
        out[fam] = res
        if a.dump_dir:                                   # per-query features/targets for the cross-system detector (meta_lomo.py)
            os.makedirs(a.dump_dir, exist_ok=True)
            mech = mech_name(a)
            fn = os.path.join(a.dump_dir, f"{mech}_{a.policy}_p{a.p}_s{a.seed}_{fam}.npz")
            np.savez_compressed(fn, mech=mech, policy=a.policy, p=a.p, seed=a.seed, family=fam,
                                feat_names=np.array(FEATS), X=np.stack([scores[k] for k in FEATS], 1),
                                R_rr=R_rr, R_oi=R_oi, e_rr=e_rr, e_oi=e_oi, inter=inter, contr=contr)
    return out

def run_meta(script=__file__):
    """Provenance for every jsonl line (HANDOFF rule 3): git commit + dirty flag, script hash, GPU, host."""
    import hashlib, platform, socket, subprocess
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout.strip().splitlines()
    except Exception:
        gpu = []
    from provenance import git_info
    return {**git_info(), "script": os.path.basename(script),
            "script_sha256": hashlib.sha256(open(script, "rb").read()).hexdigest(),
            "gpu_name": gpu[0] if gpu else None, "device": "cpu", "host": socket.gethostname(),
            "python": platform.python_version(), "numpy": np.__version__,
            "omp_threads": os.environ.get("OMP_NUM_THREADS"), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=6); ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--h", type=float, default=0.1); ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--sigma0", type=float, default=1.0); ap.add_argument("--wall", type=float, default=None)
    ap.add_argument("--rot", type=float, default=0.0); ap.add_argument("--env_seed", type=int, default=0)
    ap.add_argument("--backend", default="rff", choices=["rff", "torch"]); ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--cosine", type=int, default=1)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--contact", type=float, default=0.0); ap.add_argument("--restitution", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--policy", default="uniform")
    ap.add_argument("--n_train", type=int, default=4000); ap.add_argument("--n_cal", type=int, default=2000)
    ap.add_argument("--n_q", type=int, default=2000); ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--E", type=int, default=5); ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--D", type=int, default=512); ap.add_argument("--ell", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=1e-4); ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--families", nargs="+", default=["support", "local", "uniform", "flip"])
    ap.add_argument("--dump_dir", default="");
    ap.add_argument("--tag", default=""); ap.add_argument("--out", default="results/cfrisk_synth.jsonl")
    a = ap.parse_args()
    t0 = time.time()
    res = run(a)
    meta = run_meta(); meta["device"] = "cuda" if a.backend == "torch" else "cpu"
    if a.backend == "torch":
        import torch_models; meta["torch_models_sha256"] = __import__("hashlib").sha256(open(torch_models.__file__, "rb").read()).hexdigest()
    rec = {"exp": "cfrisk_synth", "tag": a.tag, "args": vars(a), "result": res, "wall_s": time.time() - t0, **meta}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: (v["switch"] if isinstance(v, dict) and "switch" in v else v) for k, v in res.items()}))

if __name__ == "__main__":
    main()
