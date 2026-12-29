"""Checks of scripts/sys_art.py: (1) b = a gives K = I (residual reuse) for every candidate; (2) on data from ART's own model
(shared model error e, disturbance with action-dependent gain and direction) ART beats residual reuse and selects a non-constant map."""
import os, sys, importlib.util
import numpy as np
sp = importlib.util.spec_from_file_location("art", os.path.join(os.path.dirname(__file__), "..", "scripts", "sys_art.py")); art = importlib.util.module_from_spec(sp); sp.loader.exec_module(art)
rng = np.random.default_rng(0); n, D, na = 4000, 6, 2
X = rng.uniform(-2, 2, (n, na)); Xb = rng.uniform(-2, 2, (n, na)); L = rng.standard_normal((D, D)) * 0.3
g = lambda x: 0.3 + np.abs(x[:, 0])                                   # disturbance gain grows with |first action dim|
def Q(x):                                                             # direction of the disturbance turns with the second dim
    th = x[:, 1] * 0.6; Qm = np.tile(np.eye(D), (len(x), 1, 1)); Qm[:, 0, 0] = np.cos(th); Qm[:, 0, 1] = -np.sin(th); Qm[:, 1, 0] = np.sin(th); Qm[:, 1, 1] = np.cos(th); return Qm
lam = np.array([3.0, 0.3, 1, 1, 1, 1]); xi = rng.standard_normal((n, D)) * np.sqrt(lam); e = rng.standard_normal((n, D)) @ L.T; E = np.tile(np.sqrt(np.diag(L @ L.T)), (n, 1))
r = e + g(X)[:, None] * np.einsum("nij,nj->ni", Q(X), xi); t = e + g(Xb)[:, None] * np.einsum("nij,nj->ni", Q(Xb), xi)
h = rng.permutation(n) % 2; F = art.fit_fold(X[h == 1], r[h == 1], E[h == 1], np.random.default_rng(1)); q = h == 0
same = art.predict(F, X[q], r[q], X[q])
for c, kr in same.items(): assert np.allclose(kr, r[q], atol=1e-6), c
P = art.predict(F, X[q], r[q], Xb[q]); sst = (t[q] ** 2).sum(); r2 = {c: 1 - ((t[q] - kr) ** 2).sum() / sst for c, kr in P.items()}; r2["rr"] = 1 - ((t[q] - r[q]) ** 2).sum() / sst
print("gamma", F["gamma"], "selected", F["sel"], {k: round(v, 3) for k, v in r2.items()})
assert F["sel"] != "const" and r2[F["sel"]] > r2["rr"] + 0.05
print("ok")
