"""A108: log-only baselines on the image systems (no twin outcome of any system is used to set the coefficients).
From the stored predictor ensemble and readout of each system (as scripts/sysimg_ab.py with REDUMP=1), on the logged
transitions of the held-out test episodes, in readout coordinates and the units of the dumps:
  slope   = sum p.t / sum p.p   (p predicted, t observed H-step increment): how much of a predicted change to believe
  persist = correlation of the residuals t - p of consecutive blocks of one episode: how much surprise carries over in time
Transport rules scored on the system's twin queries (ab_physd dump): (1, slope), (persist, 1), (persist, slope), clipped to
[0, 1.5], next to (0, 1) and (1, 1).  CWM venv.  usage: SYSIMG_IN=<base> python scripts/sysimg_factual.py K NN
-> results/sysimg_factual.jsonl"""
import json, os, sys
import numpy as np, torch
import stable_pretraining as spt
from cwm import predictor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.environ["SYSIMG_IN"]; K, NN = int(sys.argv[1]), int(sys.argv[2]); FAMS = ("support", "local", "uniform", "flip"); dev = "cuda"
SP = json.load(open(f"{ROOT}/{os.environ.get('IMGFILE', 'data/systems_img.json')}")); done = {json.loads(l)["id"] for l in open(f"{ROOT}/results/sysimg_factual.jsonl")} if os.path.exists(f"{ROOT}/results/sysimg_factual.jsonl") else set()
for n, spec in enumerate(SP):
    sid = spec["id"]
    if n % NN != K or sid in done or not all(os.path.exists(p) for p in (f"{S}/fits/{sid}/fits.pt", f"{S}/fits/{sid}/readout.pt", f"{S}/feat/{sid}.pt", f"{S}/ab_physd/{sid}.npz")): continue
    H = spec["H"]; D = dict(np.load(f"{S}/data/{sid}/meta.npz")); F = torch.load(f"{S}/feat/{sid}.pt"); Z = F["z"].float(); demo, tt = torch.tensor(D["demo"]), torch.tensor(D["t"]); z0, z1 = Z[demo, tt], Z[demo, tt + H]; act = torch.tensor(D["act"]).float(); d = z0.shape[1]
    fits = torch.load(f"{S}/fits/{sid}/fits.pt", weights_only=False)["fits"]; RO = torch.load(f"{S}/fits/{sid}/readout.pt", weights_only=False); active = RO["active"]; pa = int(active.sum()); assert fits[0]["meta"]["history"] == 1
    ro = spt.backbone.MLP(d, [1024, 1024, 1024, pa]); ro.load_state_dict(RO["state_dict"]); ro.eval(); dec = lambda x: (ro((x.reshape(-1, d) - RO["xm"]) / RO["xs"]) * RO["ys"] + RO["ym"]).reshape(*x.shape[:-1], pa)
    z = np.load(f"{S}/ab_physd/{sid}.npz"); sd = torch.tensor(z["sd_d"]).float(); te = np.where(D["is_test"])[0]; te = te[np.random.default_rng(1).choice(len(te), min(20000, len(te)), replace=False)]; te.sort()
    with torch.no_grad():
        P = torch.stack([predictor.predict(f, z0[te][:, None], act[te][:, None], act[te][:, None], dev)[:, 0] for f in fits]).mean(0); b = dec(z0[te]); p = ((dec(P) - b) / sd).numpy().astype(np.float64); t = ((dec(z1[te]) - b) / sd).numpy().astype(np.float64)
    slope = float((p * t).sum() / ((p * p).sum() + 1e-12)); R = t - p; key = {(a_, b_): i for i, (a_, b_) in enumerate(zip(D["demo"][te].tolist(), D["t"][te].tolist()))}
    pi = np.array([key.get((a_, b_ + H), -1) for a_, b_ in zip(D["demo"][te].tolist(), D["t"][te].tolist())]); ok = pi >= 0; persist = float((R[ok] * R[pi[ok]]).sum() / np.sqrt((R[ok] ** 2).sum() * (R[pi[ok]] ** 2).sum() + 1e-12)) if ok.sum() > 10 else 0.0
    cl = lambda v: float(np.clip(v, 0, 1.5)); rules = dict(oi=(0, 1), rr=(1, 1), slope=(1, cl(slope)), persist=(cl(persist), 1), persist_slope=(cl(persist), cl(slope))); sse = {k: 0.0 for k in rules}; sst = 0.0; m = z["active"]; r = z["r"][:, m].astype(np.float64)
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); tq = z[f"t_{f}"][:, m].astype(np.float64); sst += (tq ** 2).sum()
        for k, (a_, b_) in rules.items(): sse[k] += ((tq - a_ * r - b_ * c) ** 2).sum()
    out = dict(exp="sysimg_factual", id=sid, task=spec["task"], H=H, n_logged=int(len(te)), n_pairs=int(ok.sum()), slope=slope, persist=persist, fact_r2=float(1 - (R ** 2).sum() / (t ** 2).sum()), r2={k: float(1 - v / sst) for k, v in sse.items()})
    open(f"{ROOT}/results/sysimg_factual.jsonl", "a").write(json.dumps(out) + "\n"); print(sid, f"slope {slope:.3f} persist {persist:.3f} fact_r2 {out['fact_r2']:.3f}", {k: round(v, 3) for k, v in out["r2"].items()}, flush=True)
