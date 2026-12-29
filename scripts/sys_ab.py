"""A77: per system — world model per spec, state-level alpha-beta quantities (format of scripts/ab_dump.py) and factual
context. Input ~/cfrisk_data/sys1/data/<id>.npz, output ~/cfrisk_data/sys1/ab/<id>.npz."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from models.world_model import WorldModel
FAMS = ("support", "local", "uniform", "flip"); B = os.path.expanduser(os.environ.get("CFRISK_SYS_BASE", "~/cfrisk_data/sys1"))
ap = argparse.ArgumentParser(); ap.add_argument("--sys", required=True); a = ap.parse_args()
S = {s["id"]: s for s in json.load(open(os.path.join(ROOT, os.environ.get("SYSFILE", "data/systems_stage1.json"))))}[a.sys]; D = dict(np.load(f"{B}/data/{a.sys}.npz")); H = S["H"]
cfg = {"default": {}, "small": dict(width=128), "frac25": {}, "steps5k": dict(steps=5000), "e3": dict(E=3)}[S["wm"]]; kw = dict(seed=S["seed"], steps=20000, batch=512, lr=3e-3); kw.update(cfg)
tr = np.where(~D["is_test"])[0]
if S["wm"] == "frac25": tr = np.sort(np.random.default_rng(777 + S["seed"]).choice(tr, len(tr) // 4, replace=False))
obs, act, nxt = D["obs"], D["act"], D["nxt"]; wm = WorldModel(**kw).fit(obs[tr], act[tr], nxt[tr]); ev = D["ev"]; z, ac, y = obs[ev], act[ev], nxt[ev]
std = lambda S_, S2_: (S2_ - S_ - wm.mu_d) / wm.sd_d; active = (nxt[tr] - obs[tr]).std(0) > 1e-6; m = active
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = nxt[[last[dm] for dm in D["demo"][ev]]]; sdo = obs[tr].std(0) + 1e-8; Pa = wm.all_std(z, ac); mu_a = Pa.mean(0)
out = dict(r=(std(z, y) - mu_a).astype(np.float32), base=z + wm.mu_d + mu_a * wm.sd_d, y=y, goal=goal, sdo=sdo, sd_d=wm.sd_d, active=active, ens_a=Pa.std(0).astype(np.float32), n_act=act.shape[1])
# query-level action coverage: nearest logged training action (per-dimension std units, per action dimension)
asd = act[tr].std(0) + 1e-6; ref = torch.tensor(act[tr][np.random.default_rng(0).choice(len(tr), min(8000, len(tr)), replace=False)] / asd, dtype=torch.float32, device="cuda")
nnd = lambda A_: (torch.cdist(torch.tensor(A_ / asd, dtype=torch.float32, device="cuda"), ref).min(1).values.cpu().numpy() / np.sqrt(A_.shape[1])).astype(np.float32)
for f in FAMS:
    Pb = wm.all_std(z, D[f"{f}_ap"]); mu_b = Pb.mean(0); out[f"c_{f}"] = (mu_b - mu_a).astype(np.float32); out[f"t_{f}"] = (std(z, D[f"{f}_y_cf"]) - mu_a).astype(np.float32); out[f"ycf_{f}"] = D[f"{f}_y_cf"]
    out[f"ens_{f}"] = (Pb - Pa).std(0).astype(np.float32); out[f"adist_{f}"] = np.linalg.norm(D[f"{f}_ap"] - ac, axis=1).astype(np.float32); out[f"nn_{f}"] = nnd(D[f"{f}_ap"])
out["nn_logged"] = nnd(ac)
# ---- factual context (target logs only) ----
te = np.where(D["is_test"])[0]; te = te[np.random.default_rng(1).choice(len(te), min(20000, len(te)), replace=False)]; Pt = wm.all_std(obs[te], act[te]); et = std(obs[te], nxt[te]) - Pt.mean(0)
calib = float((et[:, m] ** 2).mean() / (Pt.std(0)[:, m] ** 2).mean()); mse_fact = float((et[:, m] ** 2).mean())
R = wm.resid_cf[:, m]; dem, tt = D["demo"][tr], D["t"][tr]; key = {(d_, t_): i for i, (d_, t_) in enumerate(zip(dem.tolist(), tt.tolist()))}
pi = np.array([key.get((d_, t_ + H), -1) for d_, t_ in zip(dem.tolist(), tt.tolist())]); ok = pi >= 0; persist = float((R[ok] * R[pi[ok]]).sum() / np.sqrt((R[ok] ** 2).sum() * (R[pi[ok]] ** 2).sum() + 1e-12)) if ok.sum() > 10 else 0.0
# tail hold-out: drop the 20% most extreme logged actions, refit (short), calibration slope of the predicted increment on them
dz = np.linalg.norm((act[tr] - act[tr].mean(0)) / asd, axis=1); thr = np.quantile(dz, 0.8); core, tail = tr[dz <= thr], tr[dz > thr]
kw2 = dict(kw); kw2["steps"] = min(kw["steps"], 5000); wt = WorldModel(**kw2).fit(obs[core], act[core], nxt[core]); sl = {}
for nm, idx in [("tail", tail), ("core", te)]:
    idx = idx[np.random.default_rng(2).choice(len(idx), min(10000, len(idx)), replace=False)]; p = wt.all_std(obs[idx], act[idx]).mean(0)[:, m]; t_ = ((nxt[idx] - obs[idx] - wt.mu_d) / wt.sd_d)[:, m]
    sl[nm] = (float((p * t_).sum() / ((p * p).sum() + 1e-12)), float(1 - ((t_ - p) ** 2).sum() / ((t_ ** 2).sum() + 1e-12)))
out["ctx"] = np.array([np.log(calib + 1e-9), np.log(mse_fact + 1e-9), persist, sl["tail"][0], sl["tail"][1], sl["core"][0], sl["core"][1], float(np.median(out["nn_logged"])), float(np.quantile(out["nn_logged"], 0.9))], dtype=np.float32)
out["ctx_names"] = np.array(["log_calib", "log_mse_fact", "persist", "tail_slope", "tail_r2", "core_slope", "core_r2", "nn_logged_med", "nn_logged_q90"])
os.makedirs(f"{B}/ab", exist_ok=True); np.savez(f"{B}/ab/{a.sys}.npz", **out)
print(json.dumps(dict(sys=a.sys, D=int(m.sum()), ctx={k: round(float(v), 3) for k, v in zip(out["ctx_names"], out["ctx"])})))
