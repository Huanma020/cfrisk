"""torch MLP backend for cfrisk_synth.py (HANDOFF Day-1 step 5, G0).

Drop-in replacements for the RFF-based models: same fit / predict / all / mean interface.
World model: ensemble of E members, each an MLP 3x256 SiLU predicting the increment y - z, trained with AdamW (lr 1e-3)
on its own bootstrap resample. All members are trained at once as one batched network (parameters carry a leading
member axis), so an E=5 ensemble costs about one network's wall time on the GPU.
"""
import math
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BatchedMLP(torch.nn.Module):
    def __init__(self, M, din, dout, width=256, depth=3, gen=None):
        super().__init__()
        dims = [din] + [width] * depth + [dout]
        self.W, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for i, o in zip(dims[:-1], dims[1:]):
            w = torch.empty(M, i, o)
            for m in range(M):                                    # default nn.Linear init, per member
                torch.nn.init.kaiming_uniform_(w[m].T, a=math.sqrt(5), generator=gen)
            bound = 1 / math.sqrt(i)
            self.W.append(torch.nn.Parameter(w))
            self.b.append(torch.nn.Parameter(torch.empty(M, 1, o).uniform_(-bound, bound, generator=gen)))

    def forward(self, x):                                         # x: (M, n, din)
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, w)
            if k < len(self.W) - 1:
                x = torch.nn.functional.silu(x)
        return x


class MLPRegs:
    """M independent MLP regressors, member m trained on rows idx[m] of (X, Y). Inputs/targets standardised with the
    statistics of all rows (shared across members, as the RFF code standardises with its own training set)."""

    def __init__(self, seed=0, width=256, depth=3, lr=1e-3, wd=1e-4, steps=3000, batch=256, out_act=None, cosine=False):
        self.seed, self.width, self.depth, self.lr, self.wd, self.steps, self.batch = seed, width, depth, lr, wd, steps, batch
        self.out_act, self.cosine = out_act, cosine

    def fit(self, X, Y, idx):
        g = torch.Generator().manual_seed(self.seed)
        X = torch.as_tensor(X, dtype=torch.float32); Y = torch.as_tensor(Y, dtype=torch.float32)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Xs, Ys = ((X - self.xm) / self.xs).to(DEV), ((Y - self.ym) / self.ys).to(DEV)
        M = len(idx)
        self.net = BatchedMLP(M, X.shape[1], Y.shape[1], self.width, self.depth, gen=g).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        lens = torch.tensor([len(i) for i in idx], device=DEV)
        L = int(lens.max())
        pad = torch.stack([torch.as_tensor(np.resize(i, L), dtype=torch.long) for i in idx]).to(DEV)   # (M, L)
        gd = torch.Generator(device=DEV).manual_seed(self.seed + 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps) if self.cosine else None
        for _ in range(self.steps):
            pos = (torch.rand(M, self.batch, generator=gd, device=DEV) * lens[:, None]).long()
            rows = torch.gather(pad, 1, pos)                     # (M, batch) row ids of each member's own sample
            loss = ((self.net(Xs[rows]) - Ys[rows]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if sched is not None: sched.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_all(self, X):                                     # (M, n, dout) numpy, original target scale
        Xs = ((torch.as_tensor(X, dtype=torch.float32) - self.xm) / self.xs).to(DEV)
        M = len(self.net.W[0])
        out = []
        for i in range(0, len(Xs), 65536):
            out.append(self.net(Xs[i:i + 65536][None].expand(M, -1, -1)).cpu())
        P = torch.cat(out, 1) * self.ys + self.ym
        return P.double().numpy()


class TorchEnsemble:
    """Same interface as cfrisk_synth.Ensemble."""

    def __init__(self, E=5, seed=0, **kw):
        self.E, self.seed, self.kw = E, seed, kw

    def fit(self, Z, A, Y, bootstrap=True):
        r = np.random.default_rng(self.seed)
        X, T = np.concatenate([Z, A], 1), Y - Z
        idx = [r.integers(0, len(X), len(X)) if bootstrap else np.arange(len(X)) for _ in range(self.E)]
        self.m = MLPRegs(seed=self.seed * 1000, **self.kw).fit(X, T, idx)
        return self

    def all(self, z, a):
        return self.m.predict_all(np.concatenate([z, a], 1)) + z[None]

    def mean(self, z, a):
        return self.all(z, a).mean(0)


def crossfit_residuals_torch(Z, A, Y, K, seed, **kw):
    """Out-of-fold residuals; the K fold models are trained together as one batched network."""
    n = len(Z); folds = np.arange(n) % K
    X, T = np.concatenate([Z, A], 1), Y - Z
    m = MLPRegs(seed=seed + 101, **kw).fit(X, T, [np.where(folds != k)[0] for k in range(K)])
    P = m.predict_all(X)                                          # (K, n, d)
    R = np.zeros_like(Y)
    for k in range(K):
        te = folds == k
        R[te] = T[te] - P[k][te]
    return R


class TorchReg:
    """Single regressor with the RFF .fit/.predict interface (used by VarModel and PairContrastModel)."""

    def __init__(self, seed=0, **kw):
        self.seed, self.kw = seed, kw

    def fit(self, X, Y):
        self.m = MLPRegs(seed=self.seed, **self.kw).fit(X, Y, [np.arange(len(X))])
        return self

    def predict(self, X):
        return self.m.predict_all(X)[0]
