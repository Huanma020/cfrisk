"""Robot world model (spec section 2 / DESIGN 10): MLP 3x512 SiLU over [s, a] predicting the standardised increment
d = (s_{t+H} - s_t - mu_d) / sd_d. Ensemble of E bootstrap members trained at once as one batched network
(code/torch_models.py). Also the cross-fitted residuals and the per-coordinate variance head used by the factual
features (sig2, ilo_*). Everything here sees only factual (logged) transitions.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
from torch_models import MLPRegs


class WorldModel:
    def __init__(self, E=5, width=512, steps=20000, batch=512, lr=1e-3, seed=0, K=3):
        self.E, self.K, self.seed = E, K, seed
        self.kw = dict(width=width, depth=3, lr=lr, steps=steps, batch=batch, cosine=True, wd=1e-4)

    def fit(self, S, A, S2):
        r = np.random.default_rng(self.seed)
        X, D = np.concatenate([S, A], 1), S2 - S
        self.mu_d, self.sd_d = D.mean(0), D.std(0) + 1e-8
        T = (D - self.mu_d) / self.sd_d
        idx = [r.integers(0, len(X), len(X)) for _ in range(self.E)]
        self.ens = MLPRegs(seed=self.seed * 1000, **self.kw).fit(X, T, idx)
        # cross-fitted residuals (standardised units) -> variance head
        folds = np.arange(len(X)) % self.K
        cf = MLPRegs(seed=self.seed * 1000 + 101, **self.kw).fit(X, T, [np.where(folds != k)[0] for k in range(self.K)])
        P = cf.predict_all(X)
        R = np.zeros_like(T)
        for k in range(self.K):
            R[folds == k] = T[folds == k] - P[k][folds == k]
        self.resid_cf = R
        vkw = dict(self.kw, width=256)
        self.var = MLPRegs(seed=self.seed * 1000 + 7, **vkw).fit(X, R ** 2, [np.arange(len(X))])
        self.var_floor = 1e-3 * (R ** 2).mean(0)
        return self

    def all_std(self, S, A):
        """(E, n, D) predicted standardised increments."""
        return self.ens.predict_all(np.concatenate([S, A], 1))

    def var_std(self, S, A):
        return np.maximum(self.var.predict_all(np.concatenate([S, A], 1))[0], self.var_floor)

    def to_std(self, S, S2):
        return (S2 - S - self.mu_d) / self.sd_d
