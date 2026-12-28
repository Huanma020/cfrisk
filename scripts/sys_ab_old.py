"""Stage 1b: systems of the other engines (RoboMimic / ManiSkill tasks of the earlier pipeline) in the format of
scripts/sys_ab.py: existing world model (/var/tmp/cfrisk/wm), alpha-beta quantities, query coverage and factual context.
Output ~/cfrisk_data/sys1/ab_x/<task>_s<seed>.npz. 4,000 random queries per system."""
import argparse, json, os, pickle, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, torch
from data.queries import trans_path, split, QDIR, FAMS
from models.world_model import WorldModel
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz")); is_test = split(D, a.seed); tr = np.where(~is_test)[0]
wm = pickle.load(open(f"/var/tmp/cfrisk/wm/{a.task}_s{a.seed}.pt", "rb")); sel = np.sort(np.random.default_rng(a.seed).choice(len(Q["ev"]), min(4000, len(Q["ev"])), replace=False)); ev = Q["ev"][sel]
obs, act, nxt = D["obs"], D["act"], D["nxt"]; H = act.shape[1] // 7; z, ac, y = obs[ev], act[ev], nxt[ev]; std = lambda S_, S2_: (S2_ - S_ - wm.mu_d) / wm.sd_d; active = (nxt[tr] - obs[tr]).std(0) > 1e-6; m = active
last = {}
for k, dm in enumerate(D["demo"]): last[dm] = k
goal = nxt[[last[dm] for dm in D["demo"][ev]]]; sdo = obs[tr].std(0) + 1e-8; Pa = wm.all_std(z, ac); mu_a = Pa.mean(0); adim = act[tr].std(0) > 1e-6
out = dict(r=(std(z, y) - mu_a).astype(np.float32), base=z + wm.mu_d + mu_a * wm.sd_d, y=y, goal=goal, sdo=sdo, sd_d=wm.sd_d, active=active, ens_a=Pa.std(0).astype(np.float32), n_act=int(adim.sum()))
asd = act[tr].std(0)[adim] + 1e-6; ref = torch.tensor(act[tr][np.random.default_rng(0).choice(len(tr), min(8000, len(tr)), replace=False)][:, adim] / asd, dtype=torch.float32, device="cuda")
nnd = lambda A_: (torch.cdist(torch.tensor(A_[:, adim] / asd, dtype=torch.float32, device="cuda"), ref).min(1).values.cpu().numpy() / np.sqrt(adim.sum())).astype(np.float32)
for f in FAMS:
    apf = Q[f"{f}_ap"][sel]; ycf = Q[f"{f}_y_cf"][sel]; Pb = wm.all_std(z, apf); mu_b = Pb.mean(0); out[f"c_{f}"] = (mu_b - mu_a).astype(np.float32); out[f"t_{f}"] = (std(z, ycf) - mu_a).astype(np.float32); out[f"ycf_{f}"] = ycf
    out[f"ens_{f}"] = (Pb - Pa).std(0).astype(np.float32); out[f"adist_{f}"] = np.linalg.norm(apf - ac, axis=1).astype(np.float32); out[f"nn_{f}"] = nnd(apf)
out["nn_logged"] = nnd(ac)
te = np.where(is_test)[0]; te = te[np.random.default_rng(1).choice(len(te), min(20000, len(te)), replace=False)]; Pt = wm.all_std(obs[te], act[te]); et = std(obs[te], nxt[te]) - Pt.mean(0)
calib = float((et[:, m] ** 2).mean() / (Pt.std(0)[:, m] ** 2).mean()); mse_fact = float((et[:, m] ** 2).mean())
R = wm.resid_cf[:, m]; dem, tt = D["demo"][tr], D["t"][tr]; key = {(d_, t_): i for i, (d_, t_) in enumerate(zip(dem.tolist(), tt.tolist()))}
pi = np.array([key.get((d_, t_ + H), -1) for d_, t_ in zip(dem.tolist(), tt.tolist())]); ok = pi >= 0; persist = float((R[ok] * R[pi[ok]]).sum() / np.sqrt((R[ok] ** 2).sum() * (R[pi[ok]] ** 2).sum() + 1e-12)) if ok.sum() > 10 else 0.0
dz = np.linalg.norm((act[tr][:, adim] - act[tr][:, adim].mean(0)) / asd, axis=1); thr = np.quantile(dz, 0.8); core, tail = tr[dz <= thr], tr[dz > thr]
if len(core) > 60000: core = np.random.default_rng(3).choice(core, 60000, replace=False)
wt = WorldModel(seed=a.seed, steps=5000, batch=512, lr=3e-3).fit(obs[core], act[core], nxt[core]); sl = {}
for nm, idx in [("tail", tail), ("core", te)]:
    idx = idx[np.random.default_rng(2).choice(len(idx), min(10000, len(idx)), replace=False)]; p = wt.all_std(obs[idx], act[idx]).mean(0)[:, m]; t_ = ((nxt[idx] - obs[idx] - wt.mu_d) / wt.sd_d)[:, m]
    sl[nm] = (float((p * t_).sum() / ((p * p).sum() + 1e-12)), float(1 - ((t_ - p) ** 2).sum() / ((t_ ** 2).sum() + 1e-12)))
out["ctx"] = np.array([np.log(calib + 1e-9), np.log(mse_fact + 1e-9), persist, sl["tail"][0], sl["tail"][1], sl["core"][0], sl["core"][1], float(np.median(out["nn_logged"])), float(np.quantile(out["nn_logged"], 0.9))], dtype=np.float32)
out["ctx_names"] = np.array(["log_calib", "log_mse_fact", "persist", "tail_slope", "tail_r2", "core_slope", "core_r2", "nn_logged_med", "nn_logged_q90"])
B = os.path.expanduser("~/cfrisk_data/sys1/ab_x"); os.makedirs(B, exist_ok=True); np.savez(f"{B}/{a.task}_s{a.seed}.npz", **out)
print(json.dumps(dict(task=a.task, seed=a.seed, D=int(m.sum()), H=H, n_act=int(adim.sum()), ctx={k: round(float(v), 3) for k, v in zip(out["ctx_names"], out["ctx"])})))
