"""A35: optional exogenous actuation noise. With CFRISK_ACT_NOISE=s > 0, every executed chunk becomes A + eps, where
eps ~ s * N(0, I) of shape (H, 7) is a deterministic function of the transition identity (demo, t). The factual
outcome and every twin outcome of the same transition share eps, so the disturbance is a genuine exogenous noise
shared across potential outcomes (an additive-noise SCM on the actuators). Logged actions stay noise-free.
Unset or 0: no change at all (default)."""
import hashlib, os
import numpy as np

SIG = float(os.environ.get("CFRISK_ACT_NOISE", "0") or 0)


def eps(demo, t, H=4):
    if SIG <= 0: return None
    h = int(hashlib.sha256(f"{demo}|{int(t)}".encode()).hexdigest()[:8], 16)
    return (SIG * np.random.RandomState(h).randn(H, 7)).astype(np.float32)


def add(A, demo, t):
    A = np.asarray(A).reshape(-1, 7); e = eps(demo, t, len(A))
    return A if e is None else (A + e).astype(A.dtype)
