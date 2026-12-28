"""A69 (exploratory, dev seeds; no held-out seeds remain): structured corrector. Output constrained to a shrinkage
combination  g_corr/s = w1(x) g^/s + w2(x) g^_O/s,  (w1, w2, w0) = softmax(MLP(x)),  so the corrected gain lies between 0
and the two estimates. Trained with pseudo-Huber loss on source tasks. Settings: loto (ten other tasks), xsim (sources
from the other simulator only). Train seeds 0-4, test 5-9. Also 'free': same MLP with an unconstrained scalar output."""
import json, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = "/var/tmp/cfrisk"; FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW; RM = ["can", "lift", "square", "tool_hang"]
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(T, s):
    out = []; dump = f"{R}/dump_dec2" if T in SIX else f"{R}/dump_dec2x"
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, X=np.concatenate([sg, ratio], 1).astype(np.float32), g=z["g"], gh=z["gh"], sc=sc))
    return out
TR = [d for T in TASKS for s in range(5) for d in load(T, s)]; TE = [d for T in TASKS for s in range(5, 10) for d in load(T, s)]; dev = "cuda"
def fit(tr, mode, seed=0, epochs=6, balance=False):
    torch.manual_seed(seed); X = torch.tensor(np.concatenate([d["X"] for d in tr]), device=dev); y = torch.tensor(np.concatenate([d["g"] / d["sc"] for d in tr]), dtype=torch.float32, device=dev)
    Xc = X.clone(); Xc[:, :2] = torch.sign(Xc[:, :2]) * torch.log1p(Xc[:, :2].abs()); mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(12, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 3 if mode == "gate" else 1)).to(dev)
    def f(X):
        Xc = X.clone(); Xc[:, :2] = torch.sign(Xc[:, :2]) * torch.log1p(Xc[:, :2].abs()); h = net((Xc - mu) / sd)
        if mode == "gate": w = torch.softmax(h, 1); return w[:, 0] * X[:, 0] + w[:, 1] * X[:, 1]
        return h[:, 0]
    opt = torch.optim.Adam(net.parameters(), 1e-3); n = len(y); steps = epochs * n // 4096; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        ix = torch.randint(0, n, (4096,), device=dev); r = f(X[ix]) - y[ix]; loss = (torch.sqrt(1 + r ** 2) - 1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return lambda Xn: f(torch.tensor(Xn, device=dev)).detach().cpu().numpy()
out = {}
for T in TASKS:
    other = [t for t in TASKS if (t in RM) != (T in RM)]; te = [d for d in TE if d["task"] == T]; o = {"gh": float(np.mean([abs(d["gh"].mean() - d["g"].mean()) for d in te]))}
    for nm, tr in [("loto", [d for d in TR if d["task"] != T]), ("xsim", [d for d in TR if d["task"] in other])]:
        for mode in ["gate", "free"]:
            m = fit(tr, mode); o[f"{nm}_{mode}"] = float(np.mean([abs((m(d["X"]) * d["sc"]).mean() - d["g"].mean()) for d in te]))
    out[T] = o; print(f"{T:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in o.items()), flush=True)
K = list(out["can"]); print("MEAN      " + "  ".join(f"{k} {np.mean([out[T][k] for T in TASKS]):.4f}" for k in K))
open(os.path.join(ROOT, "results/gain_gate.jsonl"), "a").write(json.dumps(dict(exp="gain_gate", per_task=out)) + "\n")
