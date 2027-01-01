"""A112 (exploratory): a counterfactual head shared by all systems, trained on the twins of source systems in the common
feature space of the frozen encoder.  For a query (state features z, logged action block a, alternative a') of a system with
its own predictor, the head g maps [z, a, a', logged increment, model predictions for a and a'] to the twin outcome:
    t_hat = r + c + g(.)      (t, r, c as in the dumps: twin increment, logged residual, predicted effect; feature space)
Residual reuse is g = 0; the two-coefficient family is g = (alpha - 1) r + (beta - 1) c.  Inputs are in raw feature units
divided by one scalar per system (rms of the logged increment sd), actions padded to 32 steps.
Targets: the systems of one task fold (FOLD env, default 0); sources: the other folds.  Variants (INP env): full | rc (r and c
only) | noact (no actions) | noz (no state features).  CWM venv (torch).  -> results/twin_head.jsonl"""
import json, os, sys, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.environ.get("SYSIMG_IN", "/scratch/hmn2q_cfrisk/sysimg240"); FAMS = ("support", "local", "uniform", "flip"); V = int(os.environ.get("FOLD", 0)); INP = os.environ.get("INP", "full"); NTR = int(os.environ.get("NTR", 400)); dev = "cuda"
SPL = json.load(open(f"{ROOT}/{os.environ.get('IMGFILE', 'data/systems_img.json')}")); SP = {s["id"]: s for s in SPL}; ids = [s["id"] for s in SPL if os.path.exists(f"{S}/ab_feat/{s['id']}.npz") and os.path.exists(f"{S}/feat/{s['id']}.pt")]
tk = sorted({s["task"] for s in json.load(open(f"{ROOT}/data/systems_img.json"))}); perm = np.random.default_rng(5).permutation(len(tk)); FOLD = {tk[perm[k]]: k % 5 for k in range(len(tk))}
def pad(a, H): o = np.zeros((len(a), 128), np.float32); o[:, : H * 4] = a; return o
def load(i, nsub=None, seed=0):
    sp = SP[i]; H = sp["H"]; z = np.load(f"{S}/ab_feat/{i}.npz"); D = np.load(f"{S}/data/{i}/meta.npz"); F = torch.load(f"{S}/feat/{i}.pt"); Z = F["z"].float().numpy(); ev = D["ev"]; sd = z["sd_d"].astype(np.float32); s = float(np.sqrt((sd ** 2).mean()))
    ze = Z[D["demo"][ev], D["t"][ev]]; inc = (Z[D["demo"][ev], D["t"][ev] + H] - ze) / s; r = z["r"].astype(np.float32) * sd / s; mu_a = inc - r; a = pad(D["act"][ev], H); n = len(ev); j = np.arange(n) if nsub is None else np.random.default_rng(seed).choice(n, min(nsub, n), replace=False); out = []
    hv = np.zeros((n, 6), np.float32); hv[:, [1, 4, 8, 16, 32].index(H)] = 1; hv[:, 5] = H / 32
    for f in FAMS:
        ap = pad(D[f"{f}_ap"], H); c = z[f"c_{f}"].astype(np.float32) * sd / s; t = z[f"t_{f}"].astype(np.float32) * sd / s; w = np.full(n, 1.0 / ((t / (sd / s)) ** 2).sum(1).mean(), np.float32)
        out.append(dict(ze=ze[j], a=a[j], ap=ap[j], sa=np.concatenate([a.reshape(n, 32, 4).sum(1), ap.reshape(n, 32, 4).sum(1)], 1)[j] / 8, hv=hv[j], inc=inc[j], mu=mu_a[j], r=r[j], c=c[j], t=t[j], w=w[j], isd=np.tile(s / sd, (len(j), 1))))
    return out
def X(b):
    p = {"full": ["ze", "a", "ap", "sa", "hv", "inc", "mu", "r", "c"], "rc": ["r", "c"], "noact": ["ze", "hv", "inc", "mu", "r", "c"], "noz": ["a", "ap", "sa", "hv", "inc", "mu", "r", "c"]}[INP]; return np.concatenate([b[k] for k in p], 1)
src = [i for i in ids if FOLD[SP[i]["task"]] != V]; tgt = [i for i in ids if FOLD[SP[i]["task"]] == V]; t0 = time.time(); B = [b for i in src for b in load(i, NTR)]
Xs = torch.tensor(np.concatenate([X(b) for b in B])); R_ = torch.tensor(np.concatenate([b["r"] for b in B])); C_ = torch.tensor(np.concatenate([b["c"] for b in B])); T_ = torch.tensor(np.concatenate([b["t"] for b in B])); W_ = torch.tensor(np.concatenate([b["w"] for b in B])); I_ = torch.tensor(np.concatenate([b["isd"] for b in B]))
xm, xs = Xs.mean(0), Xs.std(0).clamp_min(1e-3); print(f"fold {V} inp {INP}: {len(src)} sources, {len(tgt)} targets, {len(Xs)} rows, {Xs.shape[1]} inputs, {time.time() - t0:.0f}s", flush=True)
torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 2048), torch.nn.GELU(), torch.nn.Linear(2048, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 384)).to(dev); torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
EP = int(os.environ.get("EPOCHS", 20)); opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=float(os.environ.get("WD", 1e-2))); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(Xs) // 2048 + 1)); xm_, xs_ = xm.to(dev), xs.to(dev)
for ep in range(EP):
    pm = torch.randperm(len(Xs)); tot = 0.0
    for k in range(0, len(Xs), 2048):
        j = pm[k:k + 2048]; x = ((Xs[j].to(dev) - xm_) / xs_); p = R_[j].to(dev) + C_[j].to(dev) + net(x); loss = (W_[j].to(dev) * (((p - T_[j].to(dev)) * I_[j].to(dev)) ** 2).sum(1)).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(j)
    if ep % 5 == 4 or ep == EP - 1: print(f"epoch {ep + 1} loss {tot / len(Xs):.4f} (residual reuse = {float((W_ * (((R_ + C_ - T_) * I_) ** 2).sum(1)).mean()):.4f})", flush=True)
net.eval(); res = {}
for i in tgt:
    sse = {"reuse": 0.0, "model": 0.0, "head": 0.0}; sst = 0.0
    for b in load(i):
        with torch.no_grad(): g = torch.cat([net(((torch.tensor(X(b)[k:k + 8192]).to(dev) - xm_) / xs_)).cpu() for k in range(0, len(b["r"]), 8192)]).numpy()
        q = lambda p: float((((p - b["t"]) * b["isd"]) ** 2).sum()); sse["reuse"] += q(b["r"] + b["c"]); sse["model"] += q(b["c"]); sse["head"] += q(b["r"] + b["c"] + g); sst += float(((b["t"] * b["isd"]) ** 2).sum())
    res[i] = {k: 1 - v / sst for k, v in sse.items()}
m = {k: float(np.median([res[i][k] for i in tgt])) for k in ("model", "reuse", "head")}; ab = int(sum(res[i]["head"] > res[i]["reuse"] for i in tgt)); print(f"RESULT fold {V} inp {INP}: model {m['model']:.3f} reuse {m['reuse']:.3f} head {m['head']:.3f}; head above reuse on {ab}/{len(tgt)}", flush=True)
open(f"{ROOT}/results/twin_head.jsonl", "a").write(json.dumps(dict(exp="twin_head", fold=V, inp=INP, ntr=NTR, epochs=EP, n_src=len(src), n_tgt=len(tgt), median=m, above_reuse=ab, per_sys=res)) + "\n")
